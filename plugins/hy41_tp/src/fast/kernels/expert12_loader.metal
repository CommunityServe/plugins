// expert12_loader: the loader of expert_stream.metal's frame for a pack without loss (expert12.zig's Bank), in place of the kit's TileLoader.
// A loader thread owns 64 inputs of one weight row, and that is one row of one block of the pack: 64 bytes of sign and mantissa and 32 bytes
// of codes, six loads of 128 bits, fetched a step ahead as the 4-bit codes are. `store` builds the BF16 patterns and writes the row's
// outliers over them from the row's list: a row without outliers compares two registers a step. The words are those of the same frame over
// plain BF16 rows.
// LANES: the patterns two numbers a 32-bit lane, 16 numbers a step of the loop; else four numbers in 16-bit lanes, the form of
// expert12_tile.metal. Both launches of a layer, lanes against the other form (M5 Ultra, cold, 30 Dec): +52 us of 2,349 at 400 rows, +20 at
// 512, level at 640, -27 at 768, -70 of 3,188 at 1,024, -199 of 4,273 at 2,048. expert12.zig chooses by the slots an expert.
namespace omlx_gqmm {
template <typename G, bool PAIR, int BASE, bool LANES>
struct Loader12 {
  static_assert(G::kVPT == 64 && G::kBK == 128, "a loader thread unpacks one row of one block");
  const device packed_uint4* sm;
  const device packed_uint4* ex;
  const device uint* cols;
  const device bfloat* escapes;
  const short row;
  const short col;
  uint at, end;
  int first;
  uint4 s[4];
  uint4 c[2];

  // `row0`: the tile's first weight row in the bank (gate rows where PAIR), `row1`: its first up row. Both are multiples of 32.
  METAL_FUNC Loader12(
      const device uchar* sign_mant,
      const device uchar* exps,
      const device uint* offsets,
      const device uint* cols_,
      const device bfloat* escapes_,
      const size_t row0,
      const size_t row1,
      const int K,
      const uint lid) thread
      : cols(cols_),
        escapes(escapes_),
        row(short(lid / G::kTPR)),
        col(short((lid % G::kTPR) * G::kVPT)) {
    // The kit's pairing: 16 gate rows, their 16 up rows, the next 16 gate rows, their up rows.
    const size_t a = PAIR ? (((row >> 4) & 1) ? row1 : row0) + size_t(((row >> 5) << 4) + (row & 15)) : row0 + size_t(row);
    const size_t block = (a / 32) * size_t(K / 64) + size_t(col / 64);
    sm = (const device packed_uint4*)(sign_mant + block * 2048 + (a % 32) * 64);
    ex = (const device packed_uint4*)(exps + block * 1024 + (a % 32) * 32);
    at = offsets[a];
    end = offsets[a + 1];
    first = col;
  }

  // Step `kb` is two blocks of 64 inputs further.
  METAL_FUNC void fetch(const int kb) thread {
    const device packed_uint4* ps = sm + size_t(kb) * 256;
    const device packed_uint4* pc = ex + size_t(kb) * 128;
    s[0] = uint4(ps[0]);
    s[1] = uint4(ps[1]);
    s[2] = uint4(ps[2]);
    s[3] = uint4(ps[3]);
    c[0] = uint4(pc[0]);
    c[1] = uint4(pc[1]);
    first = kb * G::kBK + col;
  }

  METAL_FUNC void store(threadgroup bfloat* Ws) thread {
    threadgroup bfloat* dst = Ws + row * (G::kBK + 8) + col;
    if constexpr (LANES) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; i++) {
        const uint4 sb = s[i];
        const uint2 cc = (i % 2) ? uint2(c[i / 2].z, c[i / 2].w) : uint2(c[i / 2].x, c[i / 2].y);
        const uint4 cd = uint4(cc.x, cc.x >> 16, cc.y, cc.y >> 16);
        // Bytes 0 and 1 of a word, then bytes 2 and 3, each in a half; their codes the same way.
        const uint4 p01 = (sb & 0xffu) | ((sb << 8) & 0x00ff0000u);
        const uint4 p23 = ((sb >> 16) & 0xffu) | ((sb >> 8) & 0x00ff0000u);
        const uint4 e01 = (cd & 0xfu) | ((cd << 12) & 0x000f0000u);
        const uint4 e23 = ((cd >> 8) & 0xfu) | ((cd << 4) & 0x000f0000u);
        const uint4 w01 = (((p01 << 8) | p01) & 0x807f807fu) + (e01 << 7) + uint(BASE * 0x00800080);
        const uint4 w23 = (((p23 << 8) | p23) & 0x807f807fu) + (e23 << 7) + uint(BASE * 0x00800080);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++)
          *(threadgroup vec<bfloat, 4>*)(dst + 16 * i + 4 * j) = as_type<vec<bfloat, 4>>(as_type<ushort4>(uint2(w01[j], w23[j])));
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 16; i++) {
        const ushort4 sb = ushort4(as_type<uchar4>(s[i / 4][i % 4]));
        const uint cd = c[i / 8][(i % 8) / 2] >> (16 * (i % 2));
        const ushort4 e = ushort4(ushort(cd & 15u), ushort((cd >> 4) & 15u), ushort((cd >> 8) & 15u), ushort((cd >> 12) & 15u));
        *(threadgroup vec<bfloat, 4>*)(dst + 4 * i) =
            as_type<vec<bfloat, 4>>(ushort4((sb & ushort(0x80)) << ushort(8) | (e + ushort(BASE)) << ushort(7) | (sb & ushort(0x7f))));
      }
    }
    // LIST: the row's outliers that lie in this thread's 64 inputs; the other thread of the row writes the other half.
    while (at < end && int(cols[at]) < first + 64) {
      const int j = int(cols[at]) - first;
      if (j >= 0) dst[j] = escapes[at];
      ++at;
    }
  }
};
}  // namespace omlx_gqmm
