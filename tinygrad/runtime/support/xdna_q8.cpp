// One FLM Q8_0 tile contains eight [32-row] BF16 scale vectors followed by
// 256 [32-row] signed code vectors. Each scale covers 32 consecutive features.
extern "C" void q8_reset(float *out) {
  for (unsigned row = 0; row < 32; ++row) out[row] = 0.0f;
}

extern "C" void q8_accumulate(const float *activation, const unsigned char *tile, float *out, unsigned chunk) {
  const float *x = activation + chunk * 256;
  const signed char *codes = (const signed char *)(tile + 512);
  for (unsigned group = 0; group < 8; ++group) {
    for (unsigned row = 0; row < 32; ++row) {
      unsigned offset = 2 * (group * 32 + row);
      unsigned bits = ((unsigned)tile[offset] << 16) | ((unsigned)tile[offset+1] << 24);
      float scale = __builtin_bit_cast(float, bits);
      float sum = out[row];
      for (unsigned col = group*32; col < (group+1)*32; ++col) {
        float weight = scale * (float)codes[col*32+row];
        sum += x[col] * weight;
      }
      out[row] = sum;
    }
  }
}
