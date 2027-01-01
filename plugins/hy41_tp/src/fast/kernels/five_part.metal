const int behind = g - NT, q_groups = QN / (OUTS * SGS);
const bool first = behind < q_groups;
const int N = first ? QN : KN;
const int e = ((first ? behind : behind - q_groups) * SGS + int(simdgroup_index_in_threadgroup)) * OUTS;
#ifdef HY_BF16
const device bfloat* w = first ? q_w : kv_w;
#else
const device uint* w = first ? q_w : kv_w;
const device bfloat* s = first ? q_s : kv_s;
const device bfloat* b = first ? q_b : kv_b;
#endif
device float* out = first ? q_rows : kv_rows;
