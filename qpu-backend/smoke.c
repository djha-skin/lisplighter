#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <string.h>
extern int ll_qpu_create(const char*,void**);
extern int ll_qpu_create_cached(const char*,uint32_t,void**);
extern void ll_qpu_cache_stats(void*,uint64_t*,uint64_t*,uint64_t*);
extern int ll_qpu_sgemm_cached(void*,const float*,size_t,const float*,size_t,float*,size_t,uint32_t,uint32_t,uint32_t,uint32_t);
extern void ll_qpu_destroy(void*);
extern const char*ll_qpu_last_error(void);
extern int ll_qpu_sgemm(void*,const float*,size_t,const float*,size_t,float*,size_t,uint32_t,uint32_t,uint32_t);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
 if(argc>2)return 2;
 int resident=argc==2&&!strcmp(argv[1],"--resident");
 void*ctx=NULL;
 if(resident?ll_qpu_create_cached(NULL,8,&ctx):ll_qpu_create(argc==2?argv[1]:NULL,&ctx)){
   puts(ll_qpu_last_error());return 1;
 }
 int s[][3]={{32,16,64},{1,512,4096},{8,512,4096},{1,2048,512},{64,512,512},{64,512,1024},{64,1024,512},{64,64,64}};
 for(unsigned h=0;h<sizeof(s)/sizeof(s[0]);h++){
  unsigned m=s[h][0],k=s[h][1],n=s[h][2];float*a=malloc(m*k*4),*b=malloc(k*n*4),*c=malloc(m*n*4),*r=calloc(m*n,4);
  for(unsigned i=0;i<m*k;i++)a[i]=((int)(i%29)-14)/15.f;
  for(unsigned i=0;i<k*n;i++)b[i]=((int)(i%31)-15)/16.f;
  for(unsigned i=0;i<m;i++)for(unsigned l=0;l<k;l++)for(unsigned j=0;j<n;j++)r[i*n+j]+=a[i*k+l]*b[l*n+j];
  double total=0,maxerr=0;
  for(int t=0;t<4;t++){double start=now();if(resident?ll_qpu_sgemm_cached(ctx,a,m*k,b,k*n,c,m*n,m,k,n,h+1):ll_qpu_sgemm(ctx,a,m*k,b,k*n,c,m*n,m,k,n)){puts(ll_qpu_last_error());return 1;}if(t)total+=now()-start;
    for(unsigned i=0;i<m*n;i++){double e=fabs(c[i]-r[i]);if(!isfinite(c[i])||e>0.001){fprintf(stderr,"parity failed %d,%d,%d entry %u: %f/%f\n",m,k,n,i,c[i],r[i]);return 3;}if(e>maxerr)maxerr=e;}}
  printf("%u,%u,%u,%.6f s,%.3f GFLOPS,max error %.6g\n",m,k,n,total/3,2.0*m*k*n/(total/3)/1e9,maxerr);fflush(stdout);
  // Unregistered mutable B must use current data even when host address is reused.
  if(resident){
    for(unsigned i=0;i<k*n;i++)b[i]=0.0f;
    if(ll_qpu_sgemm(ctx,a,m*k,b,k*n,c,m*n,m,k,n))return 4;
    for(unsigned i=0;i<m*n;i++)if(c[i]!=0.0f)return 5;
    for(unsigned i=0;i<k*n;i++)b[i]=1.0f;
    if(ll_qpu_sgemm(ctx,a,m*k,b,k*n,c,m*n,m,k,n))return 6;
    for(unsigned i=0;i<m;i++){float expected=0.0f;for(unsigned l=0;l<k;l++)expected+=a[i*k+l];
      for(unsigned j=0;j<n;j++)if(fabs(c[i*n+j]-expected)>0.001)return 7;}
  }
  free(a);free(b);free(c);free(r);
 }
 if(resident){uint64_t hits=0,hitbytes=0,used=0;ll_qpu_cache_stats(ctx,&hits,&hitbytes,&used);
  if(!hits||!hitbytes||!used||used>8u*1024u*1024u)return 8;
  printf("Resident cache: %llu hits, %llu bytes avoided, %llu bytes used; dynamic B parity passed\n",(unsigned long long)hits,(unsigned long long)hitbytes,(unsigned long long)used);}
 ll_qpu_destroy(ctx);return 0;
}
