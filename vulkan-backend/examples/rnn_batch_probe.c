#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <string.h>
extern int ll_vk_create(void **);
extern void ll_vk_destroy(void *);
extern int ll_vk_name(void *,uint8_t*,size_t);
extern size_t ll_vk_last_error(uint8_t*,size_t);
extern int ll_vk_matmul(void*,const float*,size_t,const float*,size_t,float*,size_t,uint32_t,uint32_t,uint32_t);
extern int ll_vk_matmul_prepared(void*,const float*,size_t,const float*,size_t,float*,size_t,uint32_t,uint32_t,uint32_t,uint32_t);
static void check(int rc){if(rc){uint8_t e[512];ll_vk_last_error(e,sizeof e);fprintf(stderr,"%s\n",e);exit(1);}}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec/1000.;}
__attribute__((noinline)) static void cpu(const float*a,const float*b,float*c,int m,int k,int n){
 memset(c,0,(size_t)m*n*sizeof(float));
 for(int i=0;i<m;i++)for(int l=0;l<k;l++){float x=a[i*k+l];for(int j=0;j<n;j++)c[i*n+j]+=x*b[l*n+j];}
}
static double median(double *t){if(t[0]>t[1]){double x=t[0];t[0]=t[1];t[1]=x;}if(t[1]>t[2]){double x=t[1];t[1]=t[2];t[2]=x;}return t[0]>t[1]?t[0]:t[1];}
static void gpu(void *ctx,const float*a,const float*b,float*c,int m,int k,int n,int variant){
 int rc=variant?ll_vk_matmul_prepared(ctx,a,(size_t)m*k,b,(size_t)k*n,c,(size_t)m*n,m,k,n,variant-1):
 ll_vk_matmul(ctx,a,(size_t)m*k,b,(size_t)k*n,c,(size_t)m*n,m,k,n);check(rc);
}
int main(void){
 void *ctx=NULL;check(ll_vk_create(&ctx));uint8_t name[256];check(ll_vk_name(ctx,name,sizeof name));printf("GPU: %s\n",name);
 puts("m,k,n,cpu_us,scalar_alloc_us,scalar_prepared_us,tiled_prepared_us,tiled_speedup,max_abs_error");
 int shapes[][3]={{11,7,13},{32,4,32},{256,64,4},{256,64,8},{64,64,16},{256,64,16},{256,16,16},{256,64,32},{256,32,32},{1024,64,32},{1024,32,32},{1024,64,64},{4096,64,64},{64,1024,64},{256,256,256}};
 for(size_t s=0;s<sizeof shapes/sizeof shapes[0];s++){
  int m=shapes[s][0],k=shapes[s][1],n=shapes[s][2];
  float *a=malloc((size_t)m*k*sizeof *a),*b=malloc((size_t)k*n*sizeof *b),*c=malloc((size_t)m*n*sizeof *c),*r=malloc((size_t)m*n*sizeof *r);
  if(!a||!b||!c||!r)return 2;
  for(int i=0;i<m*k;i++)a[i]=((i%29)-14)/15.f;
  for(int i=0;i<k*n;i++)b[i]=((i%31)-15)/16.f;
  int batch=1000000/(m*k*n);if(batch<1)batch=1;if(batch>256)batch=256;
  double t[3],times[3],start,maxerr=0;volatile float sink=0;
  cpu(a,b,r,m,k,n);
  for(int i=0;i<3;i++){start=now();for(int j=0;j<batch;j++){cpu(a,b,r,m,k,n);sink+=r[j%(m*n)];}t[i]=(now()-start)/batch;}
  double ct=median(t);
  for(int v=0;v<3;v++){
   gpu(ctx,a,b,c,m,k,n,v);
   for(int i=0;i<3;i++){start=now();gpu(ctx,a,b,c,m,k,n,v);t[i]=now()-start;}
   times[v]=median(t);
   for(int i=0;i<m*n;i++){double e=fabs((double)c[i]-r[i]);if(!isfinite(c[i])||e>2e-5*k){fprintf(stderr,"Parity failure\n");return 3;}if(e>maxerr)maxerr=e;}
  }
  printf("%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.4f,%.3g\n",m,k,n,ct,times[0],times[1],times[2],ct/times[2],maxerr);fflush(stdout);
  free(a);free(b);free(c);free(r);
 }
 ll_vk_destroy(ctx);return 0;
}
