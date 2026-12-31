// Native Linux V3D userspace bridge for the separately generated, tested
// 8-QPU FP32 SGEMM kernel in Idein/py-videocore6 examples/sgemm.py (MIT).
// No Python, Vulkan or foreign inference runtime at activation time.
#define _POSIX_C_SOURCE 200809L
#include <drm/v3d_drm.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <limits.h>
#include <time.h>
#include "sgemm-kernel.h"
#include "sgemm-contiguous-kernel.h"

#define WORKSPACE_BYTES (16u*1024u*1024u)
#define MAX_CACHE_MIB 128u
#define MAX_WEIGHTS 512u
struct cached_weight {uint32_t key,k,n;size_t offset,bytes;};

struct qpu {int fd; uint32_t handle, va, size; unsigned char *map; size_t code_size; int failed,packed;size_t cache_end;unsigned num_cached;struct cached_weight cached[MAX_WEIGHTS];uint64_t cache_hits,cache_hit_bytes;};
static _Thread_local char last_error[256];
static int fail(const char *s){snprintf(last_error,sizeof last_error,"%s: %s",s,strerror(errno));return -1;}
const char *ll_qpu_last_error(void){return last_error;}
static size_t align4k(size_t x){return (x+4095)&~(size_t)4095;}
static uint32_t addr(const struct qpu *q,size_t offset){return q->va+(uint32_t)offset;}
static void cleanup(struct qpu *q){
 if(!q)return;
 if(q->map && q->map!=MAP_FAILED) munmap(q->map,q->size);
 if(q->fd>=0&&q->handle){struct drm_gem_close c={.handle=q->handle};ioctl(q->fd,DRM_IOCTL_GEM_CLOSE,&c);}
 if(q->fd>=0)close(q->fd);
 free(q);
}
static int create(const char *kernel_path, uint32_t cache_mib, void **result){
 if(!result||cache_mib>MAX_CACHE_MIB){errno=EINVAL;return fail("invalid QPU args");}
 *result=NULL;
 struct qpu *q=calloc(1,sizeof *q);if(!q)return fail("alloc QPU");
 q->fd=-1;q->size=WORKSPACE_BYTES+cache_mib*1024u*1024u;
 q->packed=cache_mib!=0;q->cache_end=WORKSPACE_BYTES;
 const unsigned char *kernel=q->packed?ll_qpu_contiguous_kernel:ll_qpu_kernel;
 q->code_size=q->packed?sizeof ll_qpu_contiguous_kernel:sizeof ll_qpu_kernel;
 if(kernel_path) {
   unsigned char candidate[sizeof ll_qpu_kernel+sizeof ll_qpu_contiguous_kernel];
   FILE *f=fopen(kernel_path,"rb");
   if(!f){cleanup(q);return fail("open kernel");}
   size_t n=fread(candidate,1,q->code_size,f);
   int extra=fgetc(f);fclose(f);
   if(n!=q->code_size||extra!=EOF||memcmp(candidate,kernel,q->code_size)){
     cleanup(q);errno=EINVAL;return fail("kernel does not match reviewed SGEMM");}
 }
 q->fd=open("/dev/dri/by-path/platform-fec00000.v3d-card",O_RDWR|O_CLOEXEC);
 if(q->fd<0){cleanup(q);return fail("open V3D");}
 struct drm_v3d_create_bo b={.size=q->size};
 if(ioctl(q->fd,DRM_IOCTL_V3D_CREATE_BO,&b)){cleanup(q);return fail("create V3D BO");}
 q->handle=b.handle;q->va=b.offset;
 if((uint64_t)q->va+q->size>UINT32_MAX){cleanup(q);errno=EOVERFLOW;return fail("GPU address range");}
 struct drm_v3d_mmap_bo mm={.handle=q->handle};
 if(ioctl(q->fd,DRM_IOCTL_V3D_MMAP_BO,&mm)){cleanup(q);return fail("mmap V3D BO");}
 q->map=mmap(NULL,q->size,PROT_READ|PROT_WRITE,MAP_SHARED,q->fd,(off_t)mm.offset);
 if(q->map==MAP_FAILED){cleanup(q);return fail("map V3D BO");}
 memcpy(q->map,kernel,q->code_size);*result=q;return 0;
}
int ll_qpu_create(const char *kernel_path, void **result){return create(kernel_path,0,result);}
int ll_qpu_create_cached(const char *kernel_path, uint32_t cache_mib, void **result){
 if(!cache_mib){errno=EINVAL;return fail("resident cache size must be positive");}
 return create(kernel_path,cache_mib,result);
}
void ll_qpu_destroy(void *ctx){cleanup(ctx);}
void ll_qpu_cache_stats(void *ctx,uint64_t *hits,uint64_t *hitbytes,uint64_t *usedbytes){
 struct qpu*q=ctx;if(!q)return;
 if(hits)*hits=q->cache_hits;
 if(hitbytes)*hitbytes=q->cache_hit_bytes;
 if(usedbytes)*usedbytes=q->cache_end-WORKSPACE_BYTES;
}
int ll_qpu_sgemm_cached(void *ctx,const float *a,size_t al,const float*b,size_t bl,float*c,size_t cl,uint32_t m,uint32_t k,uint32_t n,uint32_t key){
 struct qpu*q=ctx;
 if(!q||q->failed||!a||!b||!c||m==0||k==0||n==0||!((m<=16 && n%128==0) || (m%32==0 && n%64==0))||m>4096||k>4096||n>4096||
    al!=(size_t)m*k||bl!=(size_t)k*n||cl!=(size_t)m*n){errno=EINVAL;return fail("unsupported QPU matrix size");}
 // The verified microkernel handles 16-row x 16-column tiles.
 // Map skinny matrices to a single 16-row panel (zero pad) and split
 // eight column partitions instead of 2 row x 4 column partitions.
 uint32_t pm=m<=16?16:m, rowparts=m<=16?1:2, colparts=8/rowparts;
 size_t pal=(size_t)pm*k,pcl=(size_t)pm*n;
 size_t ao=align4k(q->code_size),bo=align4k(ao+pal*4),co=align4k(bo+bl*4),po=align4k(co+pcl*4),uo=po+8*11*4;
 if(uo+8>WORKSPACE_BYTES){errno=ENOMEM;return fail("QPU workspace size");}
 // In resident mode transpose each 16-row panel so QPU A reads are contiguous.
 if(q->packed){
   float *packed=(float *)(q->map+ao);
   for(unsigned r=0;r<pm;r+=16)for(unsigned j=0;j<k;j++)for(unsigned i=0;i<16;i++)
     packed[(size_t)r*k+(size_t)j*16+i]=r+i<m?a[(size_t)(r+i)*k+j]:0.0f;
 }else{
   memcpy(q->map+ao,a,al*4);memset(q->map+ao+al*4,0,(pal-al)*4);
 }
 // Key 0 always copies current B. Nonzero keys are caller-owned immutable slices.
 size_t weight_offset=bo;int hit=0;
 if(key&&q->packed){
   for(unsigned i=0;i<q->num_cached;i++)if(q->cached[i].key==key){
     if(q->cached[i].k!=k||q->cached[i].n!=n||q->cached[i].bytes!=bl*4){errno=EINVAL;return fail("resident key reused for different shape");}
     weight_offset=q->cached[i].offset;hit=1;break;
   }
   if(!hit&&q->num_cached<MAX_WEIGHTS&&align4k(q->cache_end+bl*4)<=q->size){
     weight_offset=q->cache_end;q->cache_end=align4k(weight_offset+bl*4);
     q->cached[q->num_cached++]=(struct cached_weight){key,k,n,weight_offset,bl*4};
   }
 }
 if(!hit)memcpy(q->map+weight_offset,b,bl*4);
 else{q->cache_hits++;q->cache_hit_bytes+=bl*4;}
 memset(q->map+co,0,pcl*4);
 uint32_t params[8][11];
 for(unsigned t=0;t<8;t++){
   unsigned row=t/colparts*(pm/rowparts),col=t%colparts*(n/colparts);
   uint32_t A[]={pm/rowparts,k,n/colparts,addr(q,ao+(size_t)row*k*4),k*4,addr(q,weight_offset+col*4),n*4,
                 addr(q,co+((size_t)row*n+col)*4),n*4,0x3f800000,0};
   memcpy(params[t],A,sizeof A);
 }
 memcpy(q->map+po,params,sizeof params);
 uint32_t uniform[]={addr(q,po),11};
 memcpy(q->map+uo,uniform,sizeof uniform);
 uint32_t handle=q->handle;
 struct drm_v3d_submit_csd s={0};
 s.cfg[0]=1u<<16;s.cfg[1]=1u<<16;s.cfg[2]=1u<<16;
 s.cfg[3]=(255u<<12)|(16u<<8)|16u;s.cfg[4]=7u;s.cfg[5]=addr(q,0);s.cfg[6]=addr(q,uo);
 s.bo_handles=(uint64_t)(uintptr_t)&handle;s.bo_handle_count=1;
 if(ioctl(q->fd,DRM_IOCTL_V3D_SUBMIT_CSD,&s)){q->failed=1;return fail("submit QPU CSD");}
 struct drm_v3d_wait_bo w={.handle=handle,.timeout_ns=5000000000ULL};
 int rc;do{rc=ioctl(q->fd,DRM_IOCTL_V3D_WAIT_BO,&w);}while(rc&&errno==EINTR);
 if(rc){q->failed=1;return fail("wait QPU CSD");}
 memcpy(c,q->map+co,cl*4);return 0;
}

int ll_qpu_sgemm(void *ctx,const float*a,size_t al,const float*b,size_t bl,float*c,size_t cl,uint32_t m,uint32_t k,uint32_t n){return ll_qpu_sgemm_cached(ctx,a,al,b,bl,c,cl,m,k,n,0);}
