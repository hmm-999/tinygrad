#include <aie2pintrin.h>

// Raw BF16 bits, no implicit narrowing: A[4][32] at 64, B at 320,
// FP32 initial accumulators at 576. Output is a header and 14 FP32 vectors.
// Input header: rounding mode (0xffffffff preserves), sequence, K (1..4).
static float widen(unsigned short bits, bool flush=false) {
  unsigned int value=(unsigned int)bits<<16;
  if (flush && !(value&0x7f800000u)) value&=0x80000000u;
  return __builtin_bit_cast(float,value);
}
extern "C" __attribute__((noinline)) float bf16_scalar_mul(float a, float b) { return a*b; }
extern "C" __attribute__((noinline)) float bf16_scalar_add(float a, float b) { return a+b; }
extern "C" __attribute__((noinline)) v32float bf16_native_mul(v32bfloat16 a, v32bfloat16 b) {
  return (v32float)mul_elem_32(a,b);
}
extern "C" __attribute__((noinline)) v32float bf16_vector_add(v32float a, v32float b) {
  return (v32float)add((v32accfloat)a,(v32accfloat)b);
}
extern "C" __attribute__((noinline)) v32float bf16_native_madd(v32bfloat16 a, v32bfloat16 b, v32float c) {
  return (v32float)add((v32accfloat)c,mul_elem_32(a,b));
}
extern "C" __attribute__((noinline)) v32float bf16_native_reduce(
    const unsigned short *a, const unsigned short *b, v32float c, unsigned int k_count) {
  v32accfloat acc=(v32accfloat)c;
  // Preserve K order. Do not use MAC, reassociation, or a horizontal reduction.
  for (unsigned int k=0; k<k_count; k++) {
    v32bfloat16 av=*(const v32bfloat16*)(a+32*k), bv=*(const v32bfloat16*)(b+32*k);
    acc=add(acc,mul_elem_32(av,bv));
  }
  return (v32float)acc;
}

extern "C" void tinygrad_kernel(const unsigned char *in, unsigned char *out) {
  const unsigned int *header=(const unsigned int*)in;
  unsigned int *result=(unsigned int*)out;
  const unsigned short *a=(const unsigned short*)(in+64), *b=(const unsigned short*)(in+320);
  const float *c=(const float*)(in+576);
  float *dst=(float*)(out+64);
  unsigned int previous_rounding=get_rnd();
  if (header[0] != 0xffffffffu) set_rnd(header[0]);
  result[0]=0x58424631u;
  result[1]=header[1];
  result[2]=previous_rounding;
  result[3]=get_rnd();
  result[4]=get_fpmulmac_mask();
  result[5]=get_fp2bf_mask();
  for (unsigned int i=6; i<16; i++) result[i]=0;
  result[8]=header[2];
  if (!header[2] || header[2]>4) { result[0]=0; set_rnd(previous_rounding); return; }
  for (unsigned int i=0; i<32; i++) {
    float av=widen(a[i]), bv=widen(b[i]);
    float product=bf16_scalar_mul(av,bv), ftz_product=bf16_scalar_mul(widen(a[i],true),widen(b[i],true));
    dst[i]=product;
    dst[2*32+i]=bf16_scalar_add(c[i],product);
    float acc=c[i], ftz_acc=c[i];
    for (unsigned int k=0; k<header[2]; k++) {
      acc=bf16_scalar_add(acc,bf16_scalar_mul(widen(a[k*32+i]),widen(b[k*32+i])));
      ftz_acc=bf16_scalar_add(ftz_acc,bf16_scalar_mul(widen(a[k*32+i],true),widen(b[k*32+i],true)));
    }
    dst[6*32+i]=acc;
    dst[8*32+i]=ftz_product;
    dst[9*32+i]=bf16_scalar_add(c[i],ftz_product);
    dst[10*32+i]=ftz_acc;
    dst[11*32+i]=av;
    dst[12*32+i]=bv;
    dst[13*32+i]=c[i];
  }
  v32bfloat16 av=*(const v32bfloat16*)a, bv=*(const v32bfloat16*)b;
  v32float cv=*(const v32float*)c;
  *(v32float*)(dst+1*32)=bf16_native_mul(av,bv);
  *(v32float*)(dst+3*32)=bf16_native_madd(av,bv,cv);
  v32float reloaded=*(volatile v32float*)(dst+1*32);
  *(v32float*)(dst+4*32)=bf16_vector_add(cv,reloaded);
  *(v32float*)(dst+5*32)=bf16_vector_add(cv,*(const v32float*)dst);
  *(v32float*)(dst+7*32)=bf16_native_reduce(a,b,cv,header[2]);
  result[6]=get_fpmulmac_flags();
  result[7]=get_fpf2f_flags();
  set_rnd(previous_rounding);
}
