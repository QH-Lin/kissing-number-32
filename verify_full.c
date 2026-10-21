/* Brute-force verifier of the kissing configuration in R^32:
   dense layer: (+-1)^32 from a binary code (generator matrix), middle: 128 even-sign (+-2)^8 per support,
   roots: (+-4,+-4,0^30). All vectors have squared norm 32; checks every pair has inner product <= 16. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif
static int8_t (*V)[32]; static long N;
static int nthreads=14; static int64_t gmax[64], gcnt[64];
static void *work(void *arg){ long t=(long)arg; int mx=-1000; long bad=0;
  for(long i=t;i<N;i+=nthreads){
#if defined(__ARM_FEATURE_DOTPROD)
    int8x16_t a0=vld1q_s8(V[i]),a1=vld1q_s8(V[i]+16);
#endif
    for(long j=i+1;j<N;j++){ int s;
#if defined(__ARM_FEATURE_DOTPROD)
      int32x4_t acc=vdupq_n_s32(0); acc=vdotq_s32(acc,a0,vld1q_s8(V[j])); acc=vdotq_s32(acc,a1,vld1q_s8(V[j]+16)); s=vaddvq_s32(acc);
#else
      s=0; for(int q=0;q<32;q++) s+=V[i][q]*V[j][q];
#endif
      if(s>mx)mx=s; if(s>16)bad++; } }
  gmax[t]=mx; gcnt[t]=bad; return 0; }
int main(int argc,char**argv){
  if(argc<3){fprintf(stderr,"usage: verify_full generator.txt supports.txt\n");return 1;}
  uint32_t G[64]; int k=0; char line[512]; FILE*f=fopen(argv[1],"r");
  while(fgets(line,sizeof line,f)){ if(line[0]=='#')continue; uint32_t m=0;int len=0; for(char*p=line;*p;p++) if(*p=='0'||*p=='1'){ if(*p=='1')m|=1u<<len; len++; } if(len==32)G[k++]=m; }
  fclose(f);
  uint32_t S[8192]; int ns=0; f=fopen(argv[2],"r");
  while(fgets(line,sizeof line,f)){ uint32_t m=0;int len=0; for(char*p=line;*p;p++) if(*p=='0'||*p=='1'){ if(*p=='1')m|=1u<<len; len++; } if(len==32){ if(__builtin_popcount(m)!=8){fprintf(stderr,"support weight !=8\n");return 1;} S[ns++]=m; } }
  fclose(f);
  long nd=1L<<k, nm=128L*ns, nr=4L*32*31/2; N=nd+nm+nr;
  printf("generator rows k=%d, supports=%d\nlayers: dense %ld + middle %ld + roots %ld = %ld\n",k,ns,nd,nm,nr,N);
  V=aligned_alloc(64,N*32); long c=0;
  for(long w=0;w<nd;w++){ uint32_t cw=0; for(int r=0;r<k;r++) if(w>>r&1) cw^=G[r]; for(int j=0;j<32;j++) V[c][j]=(cw>>j&1)?-1:1; c++; }
  for(int s=0;s<ns;s++){ int idx[8],q=0; for(int j=0;j<32;j++) if(S[s]>>j&1) idx[q++]=j;
    for(int p=0;p<256;p++){ if(__builtin_popcount(p)&1) continue; memset(V[c],0,32); for(int t=0;t<8;t++) V[c][idx[t]]=(p>>t&1)?-2:2; c++; } }
  for(int i=0;i<32;i++)for(int j=i+1;j<32;j++)for(int a=0;a<4;a++){ memset(V[c],0,32); V[c][i]=(a&1)?-4:4; V[c][j]=(a&2)?-4:4; c++; }
  if(c!=N){fprintf(stderr,"count mismatch\n");return 1;}
  for(long i=0;i<N;i++){ int s=0; for(int j=0;j<32;j++) s+=V[i][j]*V[i][j]; if(s!=32){fprintf(stderr,"norm error at %ld\n",i);return 1;} }
  printf("all %ld vectors have squared norm 32\n",N);
  pthread_t th[64]; for(long t=0;t<nthreads;t++) pthread_create(&th[t],0,work,(void*)t);
  int mx=-1000; long bad=0; for(int t=0;t<nthreads;t++){ pthread_join(th[t],0); if(gmax[t]>mx)mx=gmax[t]; bad+=gcnt[t]; }
  printf("pairs checked: %ld, max inner product between distinct vectors = %d (limit 16), violations = %ld\n", N*(N-1)/2, mx, bad);
  printf(bad==0 && mx<=16 ? "VALID kissing configuration of %ld points in R^32\n" : "INVALID\n", N);
  return bad!=0;
}
