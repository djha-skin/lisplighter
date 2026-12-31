// Share a Vulkan-exported DMA-BUF with the reviewed packed-A QPU kernel.
// No CPU mapping of the tensor arena. Reviewed MIT packed microkernel,
// overwrite-only and batched loop variants; see generator and license.
#define _POSIX_C_SOURCE 200809L
#include "shared-qpu.h"
#include "sgemm-overwrite-kernel.h"
#include "sgemm-batched-kernel.h"
#include "sgemm-prefetch-kernel.h"
#include "sgemm-batch-prefetch-kernel.h"
#include <drm/v3d_drm.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct {uint32_t m,k,n,batch,calls;double wait;} ShapeTiming;
struct SharedQpu {ShapeTiming shapes[128];uint32_t nshape;int fd;uint32_t arena_handle,arena_va,words,code_handle,code_va;unsigned char *code;int failed;uint64_t calls,macs;double prepare,submit,wait;};
static _Thread_local char message[256];
const char *ll_sq_error(void){return message;}
static int fail(const char*s){snprintf(message,sizeof message,"%s: %s",s,strerror(errno));return -1;}
static double tick(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void record_shape(SharedQpu*q,uint32_t m,uint32_t k,uint32_t n,uint32_t batch,double wait){
 unsigned i=0;for(;i<q->nshape;i++){ShapeTiming *t=&q->shapes[i];if(t->m==m&&t->k==k&&t->n==n&&t->batch==batch)break;}
 if(i==q->nshape){if(i>=128)return;q->nshape++;q->shapes[i]=(ShapeTiming){m,k,n,batch,0,0};}q->shapes[i].calls++;q->shapes[i].wait+=wait;
}
static void close_handle(int fd,uint32_t handle){if(handle){struct drm_gem_close c={.handle=handle};ioctl(fd,DRM_IOCTL_GEM_CLOSE,&c);}}
void ll_sq_destroy(SharedQpu*q){
 if(!q)return;
 if(q->code&&q->code!=MAP_FAILED)munmap(q->code,32768);
 if(q->fd>=0){close_handle(q->fd,q->code_handle);close_handle(q->fd,q->arena_handle);close(q->fd);}free(q);
}
SharedQpu *ll_sq_create(int dmafd,uint32_t words){
 SharedQpu*q=calloc(1,sizeof *q);if(!q){fail("alloc QPU share");return NULL;}q->fd=-1;q->words=words;
 q->fd=open("/dev/dri/by-path/platform-fec00000.v3d-render",O_RDWR|O_CLOEXEC);
 if(q->fd<0){fail("open V3D");goto bad;}
 struct drm_prime_handle prime={.fd=dmafd};if(ioctl(q->fd,DRM_IOCTL_PRIME_FD_TO_HANDLE,&prime)){fail("import Vulkan DMA-BUF");goto bad;}
 q->arena_handle=prime.handle;struct drm_v3d_get_bo_offset off={.handle=prime.handle};
 if(ioctl(q->fd,DRM_IOCTL_V3D_GET_BO_OFFSET,&off)){fail("arena GPU virtual address");goto bad;}
 q->arena_va=off.offset;if((uint64_t)q->arena_va+(uint64_t)words*4>UINT32_MAX){errno=EOVERFLOW;fail("arena address");goto bad;}
 struct drm_v3d_create_bo b={.size=32768};if(ioctl(q->fd,DRM_IOCTL_V3D_CREATE_BO,&b)){fail("kernel BO");goto bad;}
 q->code_handle=b.handle;q->code_va=b.offset;
 if((uint64_t)q->code_va+32768>UINT32_MAX){errno=EOVERFLOW;fail("code address");goto bad;}
 struct drm_v3d_mmap_bo mm={.handle=b.handle};if(ioctl(q->fd,DRM_IOCTL_V3D_MMAP_BO,&mm)){fail("kernel mmap offset");goto bad;}
 q->code=mmap(NULL,32768,PROT_READ|PROT_WRITE,MAP_SHARED,q->fd,mm.offset);
 if(q->code==MAP_FAILED){fail("kernel mmap");goto bad;}
 if(sizeof ll_qpu_contiguous_kernel>4096||sizeof ll_qpu_batched_kernel>4096||sizeof ll_qpu_prefetch_kernel>4096||sizeof ll_qpu_batch_prefetch_kernel>4096){errno=EINVAL;fail("embedded code too large");goto bad;}
 memcpy(q->code,ll_qpu_contiguous_kernel,sizeof ll_qpu_contiguous_kernel);memcpy(q->code+4096,ll_qpu_batched_kernel,sizeof ll_qpu_batched_kernel);memcpy(q->code+8192,ll_qpu_prefetch_kernel,sizeof ll_qpu_prefetch_kernel);memcpy(q->code+12288,ll_qpu_batch_prefetch_kernel,sizeof ll_qpu_batch_prefetch_kernel);return q;
 bad:ll_sq_destroy(q);return NULL;
}
static int fits(SharedQpu*q,uint32_t o,uint64_t n){return o<=q->words&&n<=q->words-o;}
static int overlap(uint32_t a,uint64_t al,uint32_t b,uint64_t bl){return (uint64_t)a<b+bl&&(uint64_t)b<a+al;}
static uint32_t addr(SharedQpu*q,uint64_t o){return q->arena_va+(uint32_t)(o*4);}
uint32_t ll_sq_grid(uint32_t m,uint32_t n){
 if(m<32||n<16)return 0;
 // Match the same eight 16x16-tiled QPUs to the output shape.
 // The original 2x4 grid is still used when valid.
 if(m%32==0&&n%64==0)return 2;
 if(m%64==0&&n%32==0)return 4;
 if(m%128==0&&n%16==0)return 8;
 return 0;
}
int ll_sq_gemm(SharedQpu*q,uint32_t a,uint32_t b,uint32_t c,uint32_t m,uint32_t k,uint32_t n){
 // Same validated 2x4 partition and 16x16 microkernel as LispLighter QPU.
 // Arena A is prepacked 16-row panels; output-only C need not be initialized.
 uint32_t rowparts=ll_sq_grid(m,n);
 if(!q||q->failed||!rowparts||!k||m>8192||k>4096||n>4096||
    !fits(q,a,(uint64_t)m*k)||!fits(q,b,(uint64_t)k*n)||!fits(q,c,(uint64_t)m*n)||
    overlap(c,(uint64_t)m*n,a,(uint64_t)m*k)||overlap(c,(uint64_t)m*n,b,(uint64_t)k*n)){
  errno=EINVAL;return fail("shared GEMM shape/range");
 }
 double t0=tick();uint32_t params[8][11];const uint32_t po=16384,uo=20480;
 uint32_t colparts=8/rowparts;
 for(uint32_t t=0;t<8;t++){
  uint32_t row=t/colparts*(m/rowparts),col=t%colparts*(n/colparts);
  uint32_t p[]={m/rowparts,k,n/colparts,addr(q,a+(uint64_t)row*k),k*4,addr(q,b+col),n*4,addr(q,c+(uint64_t)row*n+col),n*4,0x3f800000,0};
  memcpy(params[t],p,sizeof p);
 }
 memcpy(q->code+po,params,sizeof params);uint32_t uniform[]={q->code_va+po,11};memcpy(q->code+uo,uniform,sizeof uniform);
 uint32_t handles[]={q->code_handle,q->arena_handle};struct drm_v3d_submit_csd s={0};
 s.cfg[0]=1u<<16;s.cfg[1]=1u<<16;s.cfg[2]=1u<<16;s.cfg[3]=(255u<<12)|(16u<<8)|16u;s.cfg[4]=7u;s.cfg[5]=q->code_va+(k>=2?8192:0);s.cfg[6]=q->code_va+uo;
 s.bo_handles=(uint64_t)(uintptr_t)handles;s.bo_handle_count=2;double t1=tick();
 if(ioctl(q->fd,DRM_IOCTL_V3D_SUBMIT_CSD,&s)){q->failed=1;return fail("submit shared QPU");}
 double t2=tick();struct drm_v3d_wait_bo w={.handle=q->arena_handle,.timeout_ns=5000000000ULL};int rc;do{rc=ioctl(q->fd,DRM_IOCTL_V3D_WAIT_BO,&w);}while(rc&&errno==EINTR);
 if(rc){q->failed=1;return fail("wait shared QPU");}
 q->calls++;q->macs+=(uint64_t)m*k*n;q->prepare+=t1-t0;q->submit+=t2-t1;double elapsed=tick()-t2;q->wait+=elapsed;record_shape(q,m,k,n,1,elapsed);return 0;
}
void ll_sq_profile(SharedQpu*q){if(q)for(unsigned i=0;i<q->nshape;i++){ShapeTiming *t=&q->shapes[i];printf("QPU_SHAPE %u %u %u %u calls=%u wait=%.6f\n",t->m,t->k,t->n,t->batch,t->calls,t->wait);}if(q)printf("SHARED_QPU calls=%llu MACs=%llu prep=%.6f submit=%.6f wait=%.6f\n",(unsigned long long)q->calls,(unsigned long long)q->macs,q->prepare,q->submit,q->wait);}

int ll_sq_gemm_batch(SharedQpu*q,uint32_t a,uint32_t b,uint32_t c,uint32_t m,uint32_t k,uint32_t n,uint32_t batch){
 uint64_t al=(uint64_t)m*k,bl=(uint64_t)k*n,cl=(uint64_t)m*n;
 if(!q||q->failed||!m||m%16||!n||n%16||!k||m>4096||k>4096||n>4096||batch<8||batch%8||batch>512||
    !fits(q,a,al*batch)||!fits(q,b,bl*batch)||!fits(q,c,cl*batch)||overlap(c,cl*batch,a,al*batch)||overlap(c,cl*batch,b,bl*batch)){
  errno=EINVAL;return fail("batched shared GEMM shape/range");
 }
 double t0=tick();uint32_t params[8][15];const uint32_t po=16384,uo=20480;uint32_t count=batch/8;
 for(uint32_t t=0;t<8;t++){
  uint32_t start=t*count;
  uint32_t p[]={m,k,n,addr(q,a+al*start),k*4,addr(q,b+bl*start),n*4,addr(q,c+cl*start),n*4,0x3f800000,0,count,(uint32_t)(al*4),(uint32_t)(bl*4),(uint32_t)(cl*4)};
  memcpy(params[t],p,sizeof p);
 }
 memcpy(q->code+po,params,sizeof params);uint32_t uniform[]={q->code_va+po,15};memcpy(q->code+uo,uniform,sizeof uniform);
 uint32_t handles[]={q->code_handle,q->arena_handle};struct drm_v3d_submit_csd s={0};
 s.cfg[0]=1u<<16;s.cfg[1]=1u<<16;s.cfg[2]=1u<<16;s.cfg[3]=(255u<<12)|(16u<<8)|16u;s.cfg[4]=7u;s.cfg[5]=q->code_va+(k>=2?12288:4096);s.cfg[6]=q->code_va+uo;
 s.bo_handles=(uint64_t)(uintptr_t)handles;s.bo_handle_count=2;double t1=tick();
 if(ioctl(q->fd,DRM_IOCTL_V3D_SUBMIT_CSD,&s)){q->failed=1;return fail("submit batched QPU");}
 double t2=tick();struct drm_v3d_wait_bo w={.handle=q->arena_handle,.timeout_ns=5000000000ULL};int rc;do{rc=ioctl(q->fd,DRM_IOCTL_V3D_WAIT_BO,&w);}while(rc&&errno==EINTR);
 if(rc){q->failed=1;return fail("wait batched QPU");}
 q->calls++;q->macs+=(uint64_t)m*k*n*batch;q->prepare+=t1-t0;q->submit+=t2-t1;double elapsed=tick()-t2;q->wait+=elapsed;record_shape(q,m,k,n,batch,elapsed);return 0;
}
