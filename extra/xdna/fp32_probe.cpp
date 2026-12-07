#include <aie2pintrin.h>

// FP32 precision probe: 32 independent (a,b,c) triples, no reductions.
// Input: 64-byte header then a[32], b[32], c[32], zero padding to 1600 bytes.
// Output: header then 12 vectors, named by fp32_probe.py.
// Header input: rounding mode (0xffffffff preserves), sequence number.
// Header output: magic, sequence, previous rounding, active rounding, FP flags.
extern "C" __attribute__((noinline)) float probe_scalar_mul(float a, float b) { return a*b; }
extern "C" __attribute__((noinline)) float probe_scalar_add(float a, float b) { return a+b; }

extern "C" __attribute__((noinline)) v32float probe_safe_mul(v32float a, v32float b) {
  return (v32float)mul_elem_32_accuracy_safe(a,b,0);
}
extern "C" __attribute__((noinline)) v32float probe_vector_add(v32float a, v32float b) {
  return (v32float)add((v32accfloat)a,(v32accfloat)b);
}
extern "C" __attribute__((noinline)) v32float probe_safe_madd(v32float a, v32float b, v32float c) {
  return (v32float)add((v32accfloat)c,mul_elem_32_accuracy_safe(a,b,0));
}
extern "C" __attribute__((noinline)) v32float probe_safe_mac(v32float a, v32float b, v32float c) {
  return (v32float)mac_elem_32_accuracy_safe(a,b,(v32accfloat)c,0,0,0);
}
extern "C" __attribute__((noinline)) v32float probe_fast_mul(v32float a, v32float b) {
  return (v32float)mul_elem_32_accuracy_fast(a,b,0);
}

extern "C" void tinygrad_kernel(const unsigned char *in, unsigned char *out) {
  const unsigned int *header=(const unsigned int*)in;
  unsigned int *result=(unsigned int*)out;
  const float *a=(const float*)(in+64), *b=a+32, *c=b+32;
  float *dst=(float*)(out+64);
  unsigned int previous_rounding=get_rnd();
  if (header[0] != 0xffffffffu) set_rnd(header[0]);
  // Save configuration for diagnosis. Do not modify exception masks.
  result[0]=0x58465031u;
  result[1]=header[1];
  result[2]=previous_rounding;
  result[3]=get_rnd();
  result[4]=get_fpmulmac_mask();
  result[5]=get_fp2bf_mask();
  for (unsigned int i=6; i<16; i++) result[i]=0;
  // noinline scalar calls and -fno-vectorize/-fno-slp-vectorize retain scalar
  // codegen: __mulsf3 for multiplication, single-lane vadd.f for addition.
  // The host reference checks that baseline too. -ffp-contract=off forbids contraction.
  for (unsigned int i=0; i<32; i++) {
    float product=probe_scalar_mul(a[i],b[i]);
    dst[i]=product;
    dst[32+i]=probe_scalar_add(a[i],b[i]);
    dst[64+i]=probe_scalar_add(c[i],product);
  }
  v32float av=*(const v32float*)a, bv=*(const v32float*)b, cv=*(const v32float*)c;
  *(v32float*)(dst+3*32)=probe_safe_mul(av,bv);
  *(v32float*)(dst+4*32)=probe_vector_add(av,bv);
  *(v32float*)(dst+5*32)=probe_safe_madd(av,bv,cv);
  *(v32float*)(dst+6*32)=probe_safe_mac(av,bv,cv);
  // Force a memory round-trip to check that materializing the product does not
  // change the accumulator's numerical interpretation.
  v32float saved_product=*(volatile v32float*)(dst+3*32);
  *(v32float*)(dst+7*32)=probe_vector_add(cv,saved_product);
  *(v32float*)(dst+8*32)=probe_fast_mul(av,bv);
  *(v32float*)(dst+9*32)=av;
  *(v32float*)(dst+10*32)=bv;
  *(v32float*)(dst+11*32)=cv;
  result[6]=get_fpmulmac_flags();
  result[7]=get_fpf2f_flags();
  set_rnd(previous_rounding);
}
