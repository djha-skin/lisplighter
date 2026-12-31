// One mapped Vulkan storage arena and a recorded compute graph.
// Host accesses only between begin/end; all intermediate ops share the arena.
// Compiler-generated SPIR-V, no raw firmware/DRM code or privileged operations.
#define _POSIX_C_SOURCE 200809L
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>
#include <time.h>
#include <unistd.h>
#include "shared-qpu.h"
#define OPS 12
#define MAX_DISPATCH 2048
static const char *names[OPS]={"gemm","element","norm","strided","mean","embedding","normrow","attention","gemm_direct","layout","gemm_regtile","gather_rows"};
typedef struct {
 VkInstance inst;VkPhysicalDevice phys;VkDevice dev;VkQueue queue;uint32_t family;
 VkBuffer buf;VkDeviceMemory mem;float *map;uint32_t words;VkPhysicalDeviceProperties props;
 VkDescriptorSetLayout dsl;VkDescriptorPool dp;VkDescriptorSet ds;VkPipelineLayout pl;VkPipeline pipe[OPS],element_pipe[8][2],normrow_pipe[3][4],layout_pipe[3],strided_pipe[3];
 VkCommandPool pool;VkCommandBuffer cmd;VkFence fence;VkQueryPool query;
 uint32_t query_bits,nops,opids[MAX_DISPATCH],subids[MAX_DISPATCH];int recording,failed;
 double optimes[OPS],elementtimes[8],normtimes[3];uint64_t opcounts[OPS],elementcounts[8],normcounts[3];double gpu_sec,submit_sec;SharedQpu*qpu;int external;
} Ctx;
static _Thread_local char last[256];
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int fail(const char*s,VkResult r){snprintf(last,sizeof last,"%s (%d)",s,(int)r);return -1;}
const char *ll_rv_error(void){return last;}
static void destroy(Ctx*c){
 if(!c)return;
 if(c->dev){
  vkDeviceWaitIdle(c->dev);
  if(c->qpu)ll_sq_destroy(c->qpu);
  if(c->query)vkDestroyQueryPool(c->dev,c->query,NULL);
  if(c->fence)vkDestroyFence(c->dev,c->fence,NULL);
  if(c->pool)vkDestroyCommandPool(c->dev,c->pool,NULL);
  for(int i=0;i<OPS;i++)if(c->pipe[i])vkDestroyPipeline(c->dev,c->pipe[i],NULL);
  for(int i=0;i<8;i++)for(int j=0;j<2;j++)if(c->element_pipe[i][j])vkDestroyPipeline(c->dev,c->element_pipe[i][j],NULL);
  for(int i=0;i<3;i++)for(int j=0;j<4;j++)if(c->normrow_pipe[i][j])vkDestroyPipeline(c->dev,c->normrow_pipe[i][j],NULL);
  for(int i=0;i<3;i++){if(c->layout_pipe[i])vkDestroyPipeline(c->dev,c->layout_pipe[i],NULL);if(c->strided_pipe[i])vkDestroyPipeline(c->dev,c->strided_pipe[i],NULL);}
  if(c->pl)vkDestroyPipelineLayout(c->dev,c->pl,NULL);
  if(c->dp)vkDestroyDescriptorPool(c->dev,c->dp,NULL);
  if(c->dsl)vkDestroyDescriptorSetLayout(c->dev,c->dsl,NULL);
  if(c->map)vkUnmapMemory(c->dev,c->mem);
  if(c->buf)vkDestroyBuffer(c->dev,c->buf,NULL);
  if(c->mem)vkFreeMemory(c->dev,c->mem,NULL);
  vkDestroyDevice(c->dev,NULL);
 }
 if(c->inst)vkDestroyInstance(c->inst,NULL);
 free(c);
}
static VkResult load_pipeline(Ctx*c,const char*dir,int i,VkPipeline*out,int special,int mode2){
 char file[PATH_MAX];if(snprintf(file,sizeof file,"%s/%s.spv",dir,names[i])>=(int)sizeof file)return VK_ERROR_INITIALIZATION_FAILED;
 FILE*f=fopen(file,"rb");if(!f)return VK_ERROR_INITIALIZATION_FAILED;
 fseek(f,0,SEEK_END);long bytes=ftell(f);rewind(f);
 if(bytes<=0||bytes>1024*1024||bytes%4){fclose(f);return VK_ERROR_INITIALIZATION_FAILED;}
 uint32_t*code=malloc(bytes);if(!code){fclose(f);return VK_ERROR_OUT_OF_HOST_MEMORY;}
 if(fread(code,1,bytes,f)!=(size_t)bytes||code[0]!=0x07230203){free(code);fclose(f);return VK_ERROR_INITIALIZATION_FAILED;}fclose(f);
 VkShaderModule module=VK_NULL_HANDLE;VkShaderModuleCreateInfo si={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=bytes,.pCode=code};
 VkResult r=vkCreateShaderModule(c->dev,&si,NULL,&module);free(code);if(r)return r;
 VkComputePipelineCreateInfo ci={.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
  .stage={.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_COMPUTE_BIT,.module=module,.pName="main"},.layout=c->pl};
 VkSpecializationMapEntry entries[2]={{.constantID=0,.offset=0,.size=sizeof(uint32_t)},{.constantID=1,.offset=sizeof(uint32_t),.size=sizeof(uint32_t)}};uint32_t modes[2]={(uint32_t)special,(uint32_t)mode2};VkSpecializationInfo spec={.mapEntryCount=mode2>=0?2:1,.pMapEntries=entries,.dataSize=(mode2>=0?2:1)*sizeof(uint32_t),.pData=modes};if(special>=0)ci.stage.pSpecializationInfo=&spec;
 r=vkCreateComputePipelines(c->dev,VK_NULL_HANDLE,1,&ci,NULL,out);vkDestroyShaderModule(c->dev,module,NULL);return r;
}
#define CK(msg,expr) do{VkResult r=(expr);if(r!=VK_SUCCESS){fail(msg,r);goto bad;}}while(0)
static int create(const char*dir,uint32_t mib,int shared,void**out){
 if(!dir||!out||mib<1||mib>256)return fail("invalid resident config",VK_ERROR_INITIALIZATION_FAILED);
 *out=NULL;Ctx*c=calloc(1,sizeof *c);if(!c)return fail("allocation",VK_ERROR_OUT_OF_HOST_MEMORY);
 c->words=mib*1024u*1024u/4u;VkDeviceSize bytes=(VkDeviceSize)c->words*4;
 VkApplicationInfo ai={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.pApplicationName="LispLighter resident",.apiVersion=VK_API_VERSION_1_1};
 VkInstanceCreateInfo ii={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&ai};CK("instance",vkCreateInstance(&ii,NULL,&c->inst));
 uint32_t n=0;CK("physical device count",vkEnumeratePhysicalDevices(c->inst,&n,NULL));
 if(!n||n>128){fail("no hardware GPU",VK_ERROR_INITIALIZATION_FAILED);goto bad;}
 VkPhysicalDevice devices[128];CK("physical devices",vkEnumeratePhysicalDevices(c->inst,&n,devices));
 for(uint32_t i=0;i<n&&!c->phys;i++){
  VkPhysicalDeviceProperties p;vkGetPhysicalDeviceProperties(devices[i],&p);
  if((p.vendorID!=0x14e4&&p.vendorID!=0x8086&&p.vendorID!=0x1002)||p.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU||p.apiVersion<VK_API_VERSION_1_1||p.limits.maxStorageBufferRange<bytes||p.limits.maxComputeWorkGroupInvocations<128)continue;
  uint32_t qn=0;vkGetPhysicalDeviceQueueFamilyProperties(devices[i],&qn,NULL);if(qn>128)continue;
  VkQueueFamilyProperties q[128];vkGetPhysicalDeviceQueueFamilyProperties(devices[i],&qn,q);
  for(uint32_t j=0;j<qn;j++)if(q[j].queueCount&&(q[j].queueFlags&VK_QUEUE_COMPUTE_BIT)){
   c->phys=devices[i];c->props=p;c->family=j;c->query_bits=q[j].timestampValidBits;break;
  }
 }
 if(!c->phys){fail("no compatible physical compute GPU",VK_ERROR_INITIALIZATION_FAILED);goto bad;}
 float priority=1.0f;VkDeviceQueueCreateInfo qi={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=c->family,.queueCount=1,.pQueuePriorities=&priority};
 const char*extensions[]={VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME};
 if(shared){
  if(c->props.vendorID!=0x14e4){fail("shared QPU requires Broadcom V3D",VK_ERROR_FEATURE_NOT_PRESENT);goto bad;}
  VkPhysicalDeviceExternalBufferInfo ei={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
  VkExternalBufferProperties ep={.sType=VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
  vkGetPhysicalDeviceExternalBufferProperties(c->phys,&ei,&ep);
  if(!(ep.externalMemoryProperties.externalMemoryFeatures&VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT)){fail("DMA-BUF export unsupported",VK_ERROR_FEATURE_NOT_PRESENT);goto bad;}
 }
 VkDeviceCreateInfo di={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.queueCreateInfoCount=1,.pQueueCreateInfos=&qi,.enabledExtensionCount=shared?2:0,.ppEnabledExtensionNames=shared?extensions:NULL};CK("device",vkCreateDevice(c->phys,&di,NULL,&c->dev));vkGetDeviceQueue(c->dev,c->family,0,&c->queue);
 VkExternalMemoryBufferCreateInfo eb={.sType=VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
 VkBufferCreateInfo bi={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.pNext=shared?&eb:NULL,.size=bytes,.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};CK("arena buffer",vkCreateBuffer(c->dev,&bi,NULL,&c->buf));
 VkMemoryRequirements mr;vkGetBufferMemoryRequirements(c->dev,c->buf,&mr);
 VkPhysicalDeviceMemoryProperties mp;vkGetPhysicalDeviceMemoryProperties(c->phys,&mp);
 uint32_t index=UINT32_MAX;
 for(uint32_t j=0;j<mp.memoryTypeCount;j++)if((mr.memoryTypeBits&(1u<<j))&&(mp.memoryTypes[j].propertyFlags&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))==(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)){index=j;if(mp.memoryTypes[j].propertyFlags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT)break;}
 if(index==UINT32_MAX){fail("no coherent mapped arena memory",VK_ERROR_FEATURE_NOT_PRESENT);goto bad;}
 VkMemoryDedicatedAllocateInfo dedicated={.sType=VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,.buffer=c->buf};
 VkExportMemoryAllocateInfo export={.sType=VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,.pNext=&dedicated,.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
 VkMemoryAllocateInfo mi={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.pNext=shared?&export:NULL,.allocationSize=mr.size,.memoryTypeIndex=index};CK("arena allocate",vkAllocateMemory(c->dev,&mi,NULL,&c->mem));CK("arena bind",vkBindBufferMemory(c->dev,c->buf,c->mem,0));CK("arena map",vkMapMemory(c->dev,c->mem,0,bytes,0,(void**)&c->map));
 if(shared){
  PFN_vkGetMemoryFdKHR getfd=(PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(c->dev,"vkGetMemoryFdKHR");
  if(!getfd){fail("DMA-BUF fd function missing",VK_ERROR_EXTENSION_NOT_PRESENT);goto bad;}
  int fd=-1;VkMemoryGetFdInfoKHR fdi={.sType=VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,.memory=c->mem,.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
  CK("export arena DMA-BUF",getfd(c->dev,&fdi,&fd));c->qpu=ll_sq_create(fd,c->words);close(fd);
  if(!c->qpu){snprintf(last,sizeof last,"%s",ll_sq_error());goto bad;}
 }
 VkDescriptorSetLayoutBinding bind={.binding=0,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1,.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
 VkDescriptorSetLayoutCreateInfo dl={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,.bindingCount=1,.pBindings=&bind};CK("descriptor layout",vkCreateDescriptorSetLayout(c->dev,&dl,NULL,&c->dsl));
 VkDescriptorPoolSize ps={.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.descriptorCount=1};VkDescriptorPoolCreateInfo dp={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,.maxSets=1,.poolSizeCount=1,.pPoolSizes=&ps};CK("descriptor pool",vkCreateDescriptorPool(c->dev,&dp,NULL,&c->dp));
 VkDescriptorSetAllocateInfo da={.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,.descriptorPool=c->dp,.descriptorSetCount=1,.pSetLayouts=&c->dsl};CK("descriptor set",vkAllocateDescriptorSets(c->dev,&da,&c->ds));
 VkDescriptorBufferInfo db={.buffer=c->buf,.offset=0,.range=bytes};VkWriteDescriptorSet wd={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=c->ds,.dstBinding=0,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&db};vkUpdateDescriptorSets(c->dev,1,&wd,0,NULL);
 VkPushConstantRange range={.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT,.size=64};VkPipelineLayoutCreateInfo li={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,.setLayoutCount=1,.pSetLayouts=&c->dsl,.pushConstantRangeCount=1,.pPushConstantRanges=&range};CK("pipeline layout",vkCreatePipelineLayout(c->dev,&li,NULL,&c->pl));
 for(int i=0;i<OPS;i++){VkResult r=load_pipeline(c,dir,i,&c->pipe[i],-1,-1);if(r){fail(names[i],r);goto bad;}}
 for(int i=0;i<8;i++)for(int j=0;j<2;j++){VkResult r=load_pipeline(c,dir,1,&c->element_pipe[i][j],i,j);if(r){fail("element specialization",r);goto bad;}}
 for(int i=0;i<3;i++)for(int j=0;j<4;j++){VkResult r=load_pipeline(c,dir,6,&c->normrow_pipe[i][j],i,j);if(r){fail("normrow specialization",r);goto bad;}}
 for(int i=0;i<3;i++){VkResult r=load_pipeline(c,dir,9,&c->layout_pipe[i],i,-1);if(r){fail("layout specialization",r);goto bad;}r=load_pipeline(c,dir,3,&c->strided_pipe[i],i,-1);if(r){fail("strided specialization",r);goto bad;}}
 VkCommandPoolCreateInfo pi={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,.queueFamilyIndex=c->family};CK("command pool",vkCreateCommandPool(c->dev,&pi,NULL,&c->pool));
 VkCommandBufferAllocateInfo ca={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=c->pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};CK("command buffer",vkAllocateCommandBuffers(c->dev,&ca,&c->cmd));
 VkFenceCreateInfo fi={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};CK("fence",vkCreateFence(c->dev,&fi,NULL,&c->fence));
 if(c->query_bits){VkQueryPoolCreateInfo q={.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,.queryType=VK_QUERY_TYPE_TIMESTAMP,.queryCount=MAX_DISPATCH+1};if(vkCreateQueryPool(c->dev,&q,NULL,&c->query)!=VK_SUCCESS)c->query=VK_NULL_HANDLE;}
 *out=c;return 0;
 bad:destroy(c);return -1;
}
int ll_rv_create(const char*dir,uint32_t mib,void**out){return create(dir,mib,0,out);}
int ll_rv_create_shared(const char*dir,uint32_t mib,void**out){return create(dir,mib,1,out);}
void ll_rv_destroy(void*ctx){destroy(ctx);}
const char*ll_rv_device(void*ctx){Ctx*c=ctx;return c?c->props.deviceName:"";}
int ll_rv_write(void*ctx,uint32_t offset,const float*data,uint32_t n){Ctx*c=ctx;if(!c||c->recording||c->failed||!data||(uint64_t)offset+n>c->words)return fail("arena write bounds/state",VK_ERROR_UNKNOWN);memcpy(c->map+offset,data,(size_t)n*4);return 0;}
int ll_rv_read(void*ctx,uint32_t offset,float*data,uint32_t n){Ctx*c=ctx;if(!c||c->recording||c->failed||!data||(uint64_t)offset+n>c->words)return fail("arena read bounds/state",VK_ERROR_UNKNOWN);memcpy(data,c->map+offset,(size_t)n*4);return 0;}
static void barrier(Ctx*c,VkPipelineStageFlags src,VkPipelineStageFlags dst,VkAccessFlags sa,VkAccessFlags da){
 VkMemoryBarrier b={.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER,.srcAccessMask=sa,.dstAccessMask=da};vkCmdPipelineBarrier(c->cmd,src,dst,0,1,&b,0,NULL,0,NULL);
}
static void ownership(Ctx*c,int to_external){
 VkBufferMemoryBarrier b={.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
 .srcAccessMask=to_external?VK_ACCESS_SHADER_WRITE_BIT:0,.dstAccessMask=to_external?0:(VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT),
 .srcQueueFamilyIndex=to_external?c->family:VK_QUEUE_FAMILY_EXTERNAL,.dstQueueFamilyIndex=to_external?VK_QUEUE_FAMILY_EXTERNAL:c->family,
 .buffer=c->buf,.offset=0,.size=VK_WHOLE_SIZE};
 vkCmdPipelineBarrier(c->cmd,to_external?VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT:VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
   to_external?VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT:VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,0,NULL,1,&b,0,NULL);
}
int ll_rv_begin(void*ctx){
 Ctx*c=ctx;if(!c||c->recording||c->failed)return fail("arena begin state",VK_ERROR_UNKNOWN);
 VkResult r=vkResetCommandBuffer(c->cmd,0);if(r)return fail("reset command",r);
 VkCommandBufferBeginInfo b={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};r=vkBeginCommandBuffer(c->cmd,&b);if(r)return fail("begin command",r);
 c->recording=1;c->nops=0;if(c->external){ownership(c,0);c->external=0;}else barrier(c,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_HOST_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
 if(c->query){vkCmdResetQueryPool(c->cmd,c->query,0,MAX_DISPATCH+1);vkCmdWriteTimestamp(c->cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,c->query,0);}
 vkCmdBindDescriptorSets(c->cmd,VK_PIPELINE_BIND_POINT_COMPUTE,c->pl,0,1,&c->ds,0,NULL);return 0;
}
static int fits(Ctx*c,uint64_t off,uint64_t length){return off<=c->words&&length<=c->words-off;}
static int valid_dispatch(Ctx*c,uint32_t op,const uint32_t*p,uint32_t x,uint32_t y,uint32_t z){
 uint64_t m,k,n,rows,cols,count,src;
 switch(op){
 case 0: case 8: case 10:
   m=p[3];k=p[4];n=p[5];
   return m&&k&&n&&m<=65536&&k<=65536&&n<=65536&&p[9]<=1&&x==(op==10?(n+15)/16:(n+31)/32)&&y==(op==10?(m+15)/16:(m+7)/8)&&
     fits(c,p[0]+(uint64_t)(z-1)*p[6],m*k)&&fits(c,p[1]+(uint64_t)(z-1)*p[7],k*n)&&
     fits(c,p[2]+(uint64_t)(z-1)*p[8],m*n);
 case 1:
   count=p[3];return y==1&&z==1&&count&&x==(count+127)/128&&p[4]<=7&&
    fits(c,p[2],count)&&fits(c,p[0],count*(p[4]==4?2:1))&&
    (p[4]!=4||(p[5]&&count%p[5]==0))&&
    ((p[4]!=0&&p[4]!=5)||fits(c,p[1],count))&&(p[4]!=1||(p[5]&&fits(c,p[1],p[5])))&&
    (p[4]!=7||(p[5]&&p[7]>=p[5]&&count%p[5]==0&&fits(c,p[1],count/p[5]*p[7])))&&
    (!p[8]||(p[5]&&count%p[5]==0&&(count/p[5])%16==0));
 case 2:
   rows=x;cols=p[4];return y==1&&z==1&&cols&&p[5]<=2&&fits(c,p[0],rows*cols)&&fits(c,p[3],rows*cols)&&
    (p[5]==2||fits(c,p[1],cols))&&(p[5]!=1||fits(c,p[2],cols));
 case 3:
   count=1;src=p[0];for(int j=0;j<4;j++){if(!p[3+j]||p[3+j]>c->words||count>c->words/p[3+j])return 0;count*=p[3+j];src+=(uint64_t)(p[3+j]-1)*p[7+j];if(src>=c->words)return 0;}
   return y==1&&z==1&&count==p[2]&&x==(count+127)/128&&fits(c,src,1)&&fits(c,p[1],count)&&(!p[11]||(p[12]&&count%p[12]==0&&(count/p[12])%16==0));
 case 4:
   count=p[2];return y==1&&z==1&&count&&p[3]&&x==(count+127)/128&&fits(c,p[0],count*p[3])&&fits(c,p[1],count);
 case 5:
   count=p[9];cols=p[7];n=p[8];if(!count||!cols||!n||count%cols||(count/cols)%n||!p[10]||!p[11]||!p[12])return 0;
   rows=count/cols/n;return y==1&&z==1&&x==(count+127)/128&&fits(c,p[0],rows*n)&&fits(c,p[1],rows*2)&&
    fits(c,p[2],cols*p[10])&&fits(c,p[3],cols*n)&&fits(c,p[4],cols*p[11])&&fits(c,p[5],cols*p[12])&&fits(c,p[6],count);
 case 6:
   rows=p[7];cols=p[4];return rows&&cols&&x==(rows+63)/64&&y==1&&z==1&&p[5]<=2&&p[8]<=3&&fits(c,p[0],rows*cols)&&fits(c,p[3],rows*cols)&&
     (p[5]==2||fits(c,p[1],cols))&&(p[5]!=1||fits(c,p[2],cols))&&((p[8]!=1&&p[8]!=3)||rows%16==0)&&
     (p[8]!=2||(p[10]&&rows%p[10]==0))&&(p[8]!=3||fits(c,p[9],rows*cols));
 case 7:
   cols=p[5];rows=(uint64_t)y*64;return x==64&&z==1&&cols&&cols<=64&&
     fits(c,p[0],rows*cols)&&fits(c,p[1],rows*cols)&&fits(c,p[2],rows*cols)&&fits(c,p[3],rows*64)&&fits(c,p[4],rows*cols);
 case 9:
   rows=p[2];cols=p[3];if(!rows||!cols||z!=1||p[4]>2)return 0;
   if(p[4]==0)return rows%16==0&&x==(cols+3)/4&&y==rows/16&&fits(c,p[0],rows*cols)&&fits(c,p[1],rows*cols);
   return p[5]&&((p[4]==1&&p[5]>=cols)||(p[4]==2&&p[5]<=cols))&&x==(cols+15)/16&&y==(rows+3)/4&&fits(c,p[0],rows*p[5])&&fits(c,p[1],rows*cols);
 case 11:
   rows=p[3];cols=p[4];n=p[5];count=rows*n;
   if(!rows||!cols||!n||y!=1||z!=1||x!=(count+127)/128||
      !fits(c,p[0],rows*cols)||!fits(c,p[1],n)||!fits(c,p[2],count))return 0;
   // A row gather is not in-place: prevent output/input/index overlaps.
   return (p[2]+count<=p[0]||p[0]+rows*cols<=p[2])&&
          (p[2]+count<=p[1]||p[1]+n<=p[2]);
 default:return 0;
 }
}
int ll_rv_dispatch(void*ctx,uint32_t op,const uint32_t*p,uint32_t x,uint32_t y,uint32_t z){
 Ctx*c=ctx;if(!c||!c->recording||c->failed||op>=OPS||!p||!x||!y||!z||c->nops>=MAX_DISPATCH||x>c->props.limits.maxComputeWorkGroupCount[0]||y>c->props.limits.maxComputeWorkGroupCount[1]||z>c->props.limits.maxComputeWorkGroupCount[2])return fail("dispatch bounds/state",VK_ERROR_UNKNOWN);
 if(!valid_dispatch(c,op,p,x,y,z))return fail("dispatch tensor bounds",VK_ERROR_UNKNOWN);
 VkPipeline pipe=op==1?c->element_pipe[p[4]][p[8]!=0]:op==6?c->normrow_pipe[p[5]][p[8]]:op==9?c->layout_pipe[p[4]]:c->pipe[op];
 if(op==3){unsigned path=p[6]==24&&p[5]==64&&p[4]==4&&p[11]==0?1:p[6]==24&&p[5]==4&&p[4]==64&&p[11]!=0&&p[12]==96?2:0;pipe=c->strided_pipe[path];}
 vkCmdBindPipeline(c->cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdPushConstants(c->cmd,c->pl,VK_SHADER_STAGE_COMPUTE_BIT,0,64,p);vkCmdDispatch(c->cmd,x,y,z);
 barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
 c->subids[c->nops]=op==1?p[4]:((op==2||op==6)?p[5]:0);c->opids[c->nops++]=op;if(c->query)vkCmdWriteTimestamp(c->cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,c->query,c->nops);return 0;
}
static int end(Ctx*c,int external){
 if(!c||!c->recording||c->failed)return fail("arena end state",VK_ERROR_UNKNOWN);
 if(external)ownership(c,1);else barrier(c,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT);
 VkResult r=vkEndCommandBuffer(c->cmd);c->recording=0;if(r){c->failed=1;return fail("end command",r);}
 r=vkResetFences(c->dev,1,&c->fence);if(r){c->failed=1;return fail("reset fence",r);}
 VkSubmitInfo s={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&c->cmd};
 double start=now();r=vkQueueSubmit(c->queue,1,&s,c->fence);if(r){c->failed=1;return fail("queue submit",r);}
 r=vkWaitForFences(c->dev,1,&c->fence,VK_TRUE,120000000000ULL);c->submit_sec+=now()-start;if(r){c->failed=1;return fail("fence wait",r);}
 if(c->query){uint64_t stamps[MAX_DISPATCH+1];r=vkGetQueryPoolResults(c->dev,c->query,0,c->nops+1,(c->nops+1)*sizeof(uint64_t),stamps,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT);
  if(!r){uint64_t mask=c->query_bits>=64?UINT64_MAX:((1ULL<<c->query_bits)-1);for(uint32_t i=0;i<c->nops;i++){double t=(double)((stamps[i+1]-stamps[i])&mask)*c->props.limits.timestampPeriod*1e-9;c->optimes[c->opids[i]]+=t;if(c->opids[i]==1)c->elementtimes[c->subids[i]]+=t;else if(c->opids[i]==2||c->opids[i]==6)c->normtimes[c->subids[i]]+=t;c->gpu_sec+=t;}}}
 for(uint32_t i=0;i<c->nops;i++){c->opcounts[c->opids[i]]++;if(c->opids[i]==1)c->elementcounts[c->subids[i]]++;else if(c->opids[i]==2||c->opids[i]==6)c->normcounts[c->subids[i]]++;}
 c->external=external;return 0;
}
int ll_rv_end(void*ctx){return end(ctx,0);}
int ll_rv_qpu_overwrites(void*ctx){
 Ctx*c=ctx;
return c&&c->qpu;
}
int ll_rv_qpu_gemm(void*ctx,uint32_t a,uint32_t b,uint32_t out,uint32_t m,uint32_t k,uint32_t n){
 Ctx*c=ctx;if(!c||!c->qpu||!c->recording||c->failed)return fail("shared QPU state",VK_ERROR_UNKNOWN);
 if(!ll_sq_grid(m,n)||!k||m>8192||k>4096||n>4096||!fits(c,a,(uint64_t)m*k)||!fits(c,b,(uint64_t)k*n)||!fits(c,out,(uint64_t)m*n))return fail("shared QPU tensor bounds",VK_ERROR_UNKNOWN);
 // The reviewed alpha=1,beta=0 kernel overwrites C. The tensor arena is released
 // to the external queue, Vulkan completion awaited, QPU completion awaited,
 // then acquired by the next Vulkan command buffer. No tensor memcpy.
 if(end(c,1))return -1;
 if(ll_sq_gemm(c->qpu,a,b,out,m,k,n)){snprintf(last,sizeof last,"%s",ll_sq_error());c->failed=1;return -1;}
 return ll_rv_begin(c);
}
void ll_rv_profile(void*ctx){Ctx*c=ctx;if(!c)return;for(int i=0;i<OPS;i++)printf("RV_OP %s calls=%llu gpu=%.6f\n",names[i],(unsigned long long)c->opcounts[i],c->optimes[i]);for(int i=0;i<8;i++)printf("RV_ELEMENT %d calls=%llu gpu=%.6f\n",i,(unsigned long long)c->elementcounts[i],c->elementtimes[i]);for(int i=0;i<3;i++)printf("RV_NORM %d calls=%llu gpu=%.6f\n",i,(unsigned long long)c->normcounts[i],c->normtimes[i]);printf("RV_TOTAL gpu=%.6f submit_wait=%.6f\n",c->gpu_sec,c->submit_sec);if(c->qpu)ll_sq_profile(c->qpu);fflush(stdout);}

int ll_rv_qpu_gemm_batch(void*ctx,uint32_t a,uint32_t b,uint32_t out,uint32_t m,uint32_t k,uint32_t n,uint32_t batch){
 Ctx*c=ctx;if(!c||!c->qpu||!c->recording||c->failed)return fail("shared batched QPU state",VK_ERROR_UNKNOWN);
 if(!m||m%16||!n||n%16||!k||m>4096||k>4096||n>4096||batch<8||batch%8||batch>512||
    !fits(c,a,(uint64_t)m*k*batch)||!fits(c,b,(uint64_t)k*n*batch)||!fits(c,out,(uint64_t)m*n*batch))return fail("shared batched QPU tensor bounds",VK_ERROR_UNKNOWN);
 if(end(c,1))return -1;
 if(ll_sq_gemm_batch(c->qpu,a,b,out,m,k,n,batch)){snprintf(last,sizeof last,"%s",ll_sq_error());c->failed=1;return -1;}
 return ll_rv_begin(c);
}

int ll_rv_qpu_batch_supported(void*ctx){Ctx*c=ctx;return c&&c->qpu&&1;}
