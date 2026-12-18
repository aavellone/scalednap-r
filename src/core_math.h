#ifndef CORE_MATH_H
#define CORE_MATH_H
// =============================================================================
// core_math.h -- portable x^y for the engines.
//
// std::pow comes from the platform's math library (glibc, Apple libm, the
// Microsoft CRT), and those libraries may round the same pow to different
// doubles. A one-ulp difference in a community value can change a near-tie
// between two moves, so the same seed could give another partition on another
// platform. core::pow is computed here from +, -, * on doubles, conversions
// between double and integer, and bit operations. IEEE 754 rounds each of these
// the same way everywhere, so the result is the same double on every platform,
// as long as the compiler keeps each operation separate (no fused multiply-add:
// see the pragma below). The error is below 0.51 ulp; checked against MPFR.
//
// Method: the table-driven logarithm and exponential of Tang (ACM TOMS 15,
// 1989, and 16, 1990), with the tables computed with mpmath at 400 bits.
//   ln x: x = 2^k z with z in [0.709, 1.418), split in 128 intervals by the
//     leading bits of x; for interval i, ln x = k ln 2 - ln(invc_i) + ln(1 + r)
//     with r = z invc_i - 1, |r| < 2^-8, formed exactly (invc_i has at most 27
//     significant bits), and ln(1 + r) from its Taylor series to r^9; the
//     result is a double-double (a value as the unevaluated sum hi + lo).
//   x^y = e^(y ln x), y ln x formed exactly in double-double; e^w: w = n ln 2 /
//     128 + r with |r| <= ln 2 / 256, e^w = 2^(n div 128) 2^((n mod 128)/128) e^r,
//     2^(j/128) from a table, e^r from its Taylor series to r^6.
// =============================================================================
// No fused multiply-add from here to the end of the translation unit: a score
// must be the same double wherever it is computed (the termination argument of
// the engines needs it). The same as building with -ffp-contract=off, which the
// Makefile and setup.py also pass; the pragma makes it hold where the flag is
// not given (the R package: CRAN does not accept the flag in Makevars).
#ifndef CORE_FP_CONTRACT_OFF
#define CORE_FP_CONTRACT_OFF
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
#endif
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace core {

namespace pow_detail {

struct DD { double hi, lo; };   ///< the value hi + lo

/// a + b = s + e exactly (Knuth).
inline DD two_sum(double a, double b) noexcept {
    const double s  = a + b;
    const double bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

/// a = hi + lo, each with at most 26 significant bits (Veltkamp; |a| < 2^995).
inline void split(double a, double& hi, double& lo) noexcept {
    const double t = 134217729.0 * a;   // 2^27 + 1
    hi = t - (t - a);
    lo = a - hi;
}

/// a * b = p + e exactly (Dekker), with no fused multiply-add.
inline DD two_prod(double a, double b) noexcept {
    const double p = a * b;
    double ah, al, bh, bl;
    split(a, ah, al);
    split(b, bh, bl);
    return {p, ((ah * bh - p) + ah * bl + al * bh) + al * bl};
}

/// a * a = p + e exactly (two_prod with b = a: one split).
inline DD two_sqr(double a) noexcept {
    const double p = a * a;
    double ah, al;
    split(a, ah, al);
    return {p, ((ah * ah - p) + 2.0 * (ah * al)) + al * al};
}

inline std::uint64_t bits_of(double x) noexcept { std::uint64_t b; std::memcpy(&b, &x, sizeof b); return b; }
inline double double_of(std::uint64_t b) noexcept { double x; std::memcpy(&x, &b, sizeof x); return x; }
/// 2^e, for -1022 <= e <= 1023.
inline double pow2(int e) noexcept { return double_of(static_cast<std::uint64_t>(e + 1023) << 52); }

struct LogEntry { double invc, logc_hi, logc_lo; };

/// z = x scaled to [double_of(LOG_OFF), 2 double_of(LOG_OFF)), about [0.709, 1.418).
inline constexpr std::uint64_t LOG_OFF = 0x3fe6b00000000000ULL;

inline constexpr double LN2_HI = 0x1.62e42fefa3800p-1;   // ln 2, 42 significant bits
inline constexpr double LN2_LO = 0x1.ef35793c76730p-45;   // ln 2 - LN2_HI
inline constexpr double INV_LN2_N = 0x1.71547652b82fep+7;   // 128 / ln 2
inline constexpr double LN2_N_HI = 0x1.62e42fef80000p-8;   // ln 2 / 128, 34 significant bits
inline constexpr double LN2_N_LO = 0x1.1cf79abc9e3b4p-43;   // ln 2 / 128 - LN2_N_HI

/// Row i: invc (at most 27 significant bits, close to 1/c, c the centre of
/// interval i; 1 for the interval holding 1) and -ln(invc) = logc_hi + logc_lo.
inline constexpr LogEntry LOG_TABLE[128] = {
    {0x1.6816818000000p+0, -0x1.5d5bde3995f30p-2, 0x1.f5c1148655df8p-56},
    {0x1.661ec6c000000p+0, -0x1.57bf75898d1fbp-2, 0x1.3dcc68a67a947p-56},
    {0x1.642c858000000p+0, -0x1.522ae0438a3d8p-2, 0x1.0fbf4d9e934bdp-56},
    {0x1.623fa78000000p+0, -0x1.4c9e0a0f72c3cp-2, 0x1.0d5b0ad4ade84p-57},
    {0x1.6058160000000p+0, -0x1.4718dc171c41bp-2, -0x1.0fb4c14b01999p-60},
    {0x1.5e75bb8000000p+0, -0x1.419b42175e8c7p-2, -0x1.66f6486bd7478p-58},
    {0x1.5c9882c000000p+0, -0x1.3c25278733184p-2, 0x1.37527e507f41cp-56},
    {0x1.5ac056c000000p+0, -0x1.36b6779ae1117p-2, 0x1.2337873fe2af2p-57},
    {0x1.58ed230000000p+0, -0x1.314f1e0535ce4p-2, 0x1.4f69909ea43dcp-56},
    {0x1.571ed3c000000p+0, -0x1.2bef07bec9354p-2, 0x1.89e2d7fd979c8p-56},
    {0x1.5555554000000p+0, -0x1.269620d34db92p-2, -0x1.60efadd485ad5p-56},
    {0x1.5390948000000p+0, -0x1.214456a2eb8d4p-2, -0x1.736e91aac475fp-57},
    {0x1.51d07ec000000p+0, -0x1.1bf9966ba6b95p-2, 0x1.c8eeb83be0e23p-57},
    {0x1.5015014000000p+0, -0x1.16b5cc89cfb73p-2, -0x1.1bf3d288dbd20p-56},
    {0x1.4e5e0a8000000p+0, -0x1.1178e84a7e47cp-2, 0x1.7263a5ed81be6p-57},
    {0x1.4cab888000000p+0, -0x1.0c42d6a0162e3p-2, -0x1.cd63cedec4f72p-61},
    {0x1.4afd6a0000000p+0, -0x1.071385f4d5862p-2, -0x1.c5b16ed4d3be3p-56},
    {0x1.49539e4000000p+0, -0x1.01eae5716c691p-2, 0x1.50690bd2068e2p-59},
    {0x1.47ae148000000p+0, -0x1.f991c6eb3b379p-3, -0x1.e665066fc2b4cp-57},
    {0x1.460cbc8000000p+0, -0x1.ef5ade51cffe6p-3, 0x1.092b2ddc705f6p-58},
    {0x1.446f864000000p+0, -0x1.e530ef7271012p-3, 0x1.d344fe0c48535p-58},
    {0x1.42d6624000000p+0, -0x1.db13da5348940p-3, 0x1.478715d0ef524p-57},
    {0x1.4141414000000p+0, -0x1.d1037f1e55e7bp-3, -0x1.5f629242466f7p-57},
    {0x1.3fb0140000000p+0, -0x1.c6ffbc8f00f71p-3, 0x1.9e58b2c54f9fap-57},
    {0x1.3e22cbc000000p+0, -0x1.bd087327bd8adp-3, 0x1.2265505aaef3fp-59},
    {0x1.3c995a4000000p+0, -0x1.b31d8543bce3dp-3, 0x1.8a63ab390d578p-57},
    {0x1.3b13b14000000p+0, -0x1.a93ed3e8ad9e3p-3, -0x1.acafa9dec1caep-57},
    {0x1.3991c2c000000p+0, -0x1.9f6c406689664p-3, -0x1.2f619605e149ap-59},
    {0x1.3813814000000p+0, -0x1.95a5ae037017fp-3, -0x1.7f58a1024b9cfp-59},
    {0x1.3698df4000000p+0, -0x1.8beafec18fe8cp-3, -0x1.4f8a8b699ec96p-58},
    {0x1.3521cfc000000p+0, -0x1.823c16ad1a3c2p-3, 0x1.8b32ce6d4722cp-57},
    {0x1.33ae45c000000p+0, -0x1.7898d89a44c73p-3, -0x1.566f6ec0785acp-58},
    {0x1.323e34c000000p+0, -0x1.6f01297b56abbp-3, -0x1.9da64046aae8dp-61},
    {0x1.30d1900000000p+0, -0x1.6574eb68c133ap-3, 0x1.3a69e1f36ee28p-57},
    {0x1.2f684bc000000p+0, -0x1.5bf4060543db2p-3, 0x1.f5f5b467c8a29p-57},
    {0x1.2e025c0000000p+0, -0x1.527e5e2a1b58dp-3, 0x1.38d4b41320354p-60},
    {0x1.2c9fb4c000000p+0, -0x1.4913d78f3b560p-3, -0x1.d514fda0090bbp-57},
    {0x1.2b404ac000000p+0, -0x1.3fb459eb928cbp-3, -0x1.6a7195c3ede7fp-57},
    {0x1.29e4128000000p+0, -0x1.365fca3159016p-3, 0x1.e55f72fffb2ffp-57},
    {0x1.288b014000000p+0, -0x1.2d16116a68139p-3, -0x1.c122e082c80d0p-57},
    {0x1.27350b8000000p+0, -0x1.23d7126c9c202p-3, 0x1.9f38161136814p-57},
    {0x1.25e2270000000p+0, -0x1.1aa2b7aa3f72ap-3, 0x1.45778ecf60d15p-58},
    {0x1.2492494000000p+0, -0x1.1178e8e27e47bp-3, -0x1.38ce2d2bf1cb7p-57},
    {0x1.2345678000000p+0, -0x1.08598b15e3a06p-3, -0x1.da4ff66e3aa23p-57},
    {0x1.21fb780000000p+0, -0x1.fe89129dbd565p-4, -0x1.4d82f752c5c5dp-60},
    {0x1.20b470c000000p+0, -0x1.ec7397d4a1120p-4, 0x1.137fcc8cbde4ap-58},
    {0x1.1f7047c000000p+0, -0x1.da7274a8446a1p-4, -0x1.787e9b1746b0cp-60},
    {0x1.1e2ef3c000000p+0, -0x1.c88580c7c4b23p-4, -0x1.78d96ac03dab6p-59},
    {0x1.1cf06ac000000p+0, -0x1.b6ac8762d5b1bp-4, 0x1.a157ef58fa04ap-59},
    {0x1.1bb4a40000000p+0, -0x1.a4e763cb1bc38p-4, 0x1.7b5ca204397afp-58},
    {0x1.1a7b960000000p+0, -0x1.9335e4d594988p-4, -0x1.70eaf4f4bbbe8p-59},
    {0x1.1945380000000p+0, -0x1.8197e2740e3f0p-4, 0x1.1834803aef5a0p-62},
    {0x1.1811810000000p+0, -0x1.700d2f4eac0e0p-4, -0x1.36a670c61e13ap-63},
    {0x1.16e0688000000p+0, -0x1.5e95a3b1791cbp-4, 0x1.71f174b66bb41p-59},
    {0x1.15b1e60000000p+0, -0x1.4d31165207eacp-4, -0x1.ed3e85945daedp-59},
    {0x1.1485f10000000p+0, -0x1.3bdf5c4d1ee63p-4, 0x1.d4b448e34bb26p-58},
    {0x1.135c810000000p+0, -0x1.2aa04924717a4p-4, 0x1.6574e3c568fddp-60},
    {0x1.12358e8000000p+0, -0x1.1973bdac65567p-4, 0x1.6f2c1b38be3d0p-58},
    {0x1.1111110000000p+0, -0x1.08598a59e3a06p-4, -0x1.147fb2d3f5bc3p-61},
    {0x1.0fef010000000p+0, -0x1.eea31a206b87bp-5, 0x1.849f92bd46cd9p-60},
    {0x1.0ecf56c000000p+0, -0x1.ccb73d0ddb2ccp-5, 0x1.ed8fb05005fd4p-59},
    {0x1.0db20a8000000p+0, -0x1.aaef2bffb10fcp-5, 0x1.7056226b5afe7p-60},
    {0x1.0c97150000000p+0, -0x1.894aa1c9fb343p-5, -0x1.28be97675f792p-60},
    {0x1.0b7e6ec000000p+0, -0x1.67c94ee54bb58p-5, -0x1.dfa7cca080007p-60},
    {0x1.0a6810c000000p+0, -0x1.466af052de3e7p-5, -0x1.a25211491e3aep-60},
    {0x1.0953f38000000p+0, -0x1.252f3108d183ep-5, 0x1.557f794cdfe6bp-59},
    {0x1.0842108000000p+0, -0x1.0415d81e74444p-5, -0x1.805cf1d6a8b77p-59},
    {0x1.073260c000000p+0, -0x1.c63d35714aaecp-6, 0x1.541846cd276eep-63},
    {0x1.0624dd4000000p+0, -0x1.849256ac8cabcp-6, -0x1.ac6d2ffbf6599p-60},
    {0x1.05197f8000000p+0, -0x1.432a92f980cc1p-6, 0x1.bedaf38fb0c3dp-60},
    {0x1.0410410000000p+0, -0x1.0205648935847p-6, -0x1.4f91d08032393p-61},
    {0x1.03091b4000000p+0, -0x1.824481588a2a5p-7, -0x1.a2b15f65e8ef4p-62},
    {0x1.0204080000000p+0, -0x1.01014f588de6dp-7, -0x1.46662bec2797ap-62},
    {0x1.0101010000000p+0, -0x1.0080549588b35p-8, -0x1.d96638cf4e121p-62},
    {0x1.0000000000000p+0, 0x0.0p+0, 0x0.0p+0},
    {0x1.fc07f00000000p-1, 0x1.fe02b6b106791p-8, -0x1.e44b538c673f4p-67},
    {0x1.f81f820000000p-1, 0x1.fc0a890fc03e4p-7, 0x1.f3db4e851a025p-64},
    {0x1.f4465a0000000p-1, 0x1.7b91acfd5b11cp-6, 0x1.893fa9f13608bp-61},
    {0x1.f07c1f0000000p-1, 0x1.f829b1e783300p-6, 0x1.b3e3f05074478p-60},
    {0x1.ecc07b4000000p-1, 0x1.39e87a97ebd60p-5, -0x1.2eea4e14b9eebp-61},
    {0x1.e9131ac000000p-1, 0x1.77458f532dcfcp-5, 0x1.19d3ca87b8d41p-59},
    {0x1.e573ac8000000p-1, 0x1.b42dd821971bfp-5, 0x1.59a2992e6c2f1p-62},
    {0x1.e1e1e20000000p-1, 0x1.f0a30a01162a7p-5, 0x1.85f3259b11022p-59},
    {0x1.de5d6e4000000p-1, 0x1.16536ee637ae1p-4, -0x1.795a3e8c22e2fp-60},
    {0x1.dae6078000000p-1, 0x1.341d78b1bd1d1p-4, -0x1.8733e45d5aeccp-59},
    {0x1.d77b654000000p-1, 0x1.51b074546183fp-4, 0x1.f2be39a2ee43ap-58},
    {0x1.d41d41c000000p-1, 0x1.6f0d295e56b4cp-4, -0x1.3cdb3222b9dd0p-59},
    {0x1.d0cb590000000p-1, 0x1.8c345d1319b21p-4, 0x1.165a151e21805p-63},
    {0x1.cd85688000000p-1, 0x1.a926d434ad564p-4, -0x1.c9d0b751c3157p-58},
    {0x1.ca4b304000000p-1, 0x1.c5e549b9bc743p-4, 0x1.83785fc7988c2p-58},
    {0x1.c71c71c000000p-1, 0x1.e2707722af2e6p-4, -0x1.c2af000115819p-61},
    {0x1.c3f8f00000000p-1, 0x1.fec9141dbeabbp-4, 0x1.51728cfa743d2p-59},
    {0x1.c0e0704000000p-1, 0x1.0d77e7a908e59p-3, 0x1.ae9dc5e8c64acp-57},
    {0x1.bdd2b88000000p-1, 0x1.1b72adc6f67a0p-3, 0x1.765811ab86d64p-57},
    {0x1.bacf914000000p-1, 0x1.29552fb9ff523p-3, 0x1.611771c4ec869p-57},
    {0x1.b7d6c3c000000p-1, 0x1.371fc28be8f75p-3, -0x1.e739a4dd29430p-57},
    {0x1.b4e81b4000000p-1, 0x1.44d2b710b7d1ep-3, 0x1.e78f65457b632p-57},
    {0x1.b203640000000p-1, 0x1.526e5e5a1b438p-3, -0x1.646ff8a44628fp-57},
    {0x1.af286bc000000p-1, 0x1.5ff3073a793d4p-3, -0x1.7460efaea6f6ep-58},
    {0x1.ac5701c000000p-1, 0x1.6d60fe139d21dp-3, -0x1.409e26930694ep-57},
    {0x1.a98ef60000000p-1, 0x1.7ab890410d909p-3, 0x1.fe36b2d74b0b3p-59},
    {0x1.a6d01a8000000p-1, 0x1.87fa05f60c911p-3, -0x1.3b3fdbfdfec45p-57},
    {0x1.a41a41c000000p-1, 0x1.9525a947456b5p-3, -0x1.05fb3e37e8730p-57},
    {0x1.a16d3f8000000p-1, 0x1.a23bc2722b563p-3, 0x1.371c46c9dad0ep-57},
    {0x1.9ec8e94000000p-1, 0x1.af3c953c0bff3p-3, -0x1.7433fcc0e8614p-60},
    {0x1.9c2d150000000p-1, 0x1.bc2866ead8cd6p-3, 0x1.20e73a20c1255p-57},
    {0x1.9999998000000p-1, 0x1.c8ff7cf9a9a22p-3, -0x1.3da27de62559cp-59},
    {0x1.970e4f8000000p-1, 0x1.d5c216b8fbb91p-3, 0x1.6e843597e4e95p-57},
    {0x1.948b0fc000000p-1, 0x1.e2707726af2e6p-3, -0x1.015dffede9addp-61},
    {0x1.920fb48000000p-1, 0x1.ef0add51c5937p-3, -0x1.615c869ea6c9ep-57},
    {0x1.8f9c190000000p-1, 0x1.fb9186b5e3e2bp-3, -0x1.baaae64f4c576p-57},
    {0x1.8d3018c000000p-1, 0x1.0402597c4d041p-2, -0x1.25b842eb0d405p-58},
    {0x1.8acb910000000p-1, 0x1.0a324e0f390e3p-2, 0x1.8fcfde8019c03p-56},
    {0x1.886e5f0000000p-1, 0x1.1058bfb6e4ad5p-2, 0x1.ebfa0ab694872p-58},
    {0x1.8618618000000p-1, 0x1.1675cacaba60ep-2, 0x1.6731f55d970e1p-60},
    {0x1.83c977c000000p-1, 0x1.1c898bdf999fbp-2, 0x1.3688e7467969ap-58},
    {0x1.8181818000000p-1, 0x1.22941fc0f7966p-2, -0x1.7675eb096235ap-56},
    {0x1.7f405fc000000p-1, 0x1.2895a168e86a3p-2, 0x1.b49a4c158e5a4p-56},
    {0x1.7d05f40000000p-1, 0x1.2e8e2bee11d31p-2, -0x1.0f4cdb90968a4p-56},
    {0x1.7ad2208000000p-1, 0x1.347dd9cf87d55p-2, -0x1.e7298afcac144p-58},
    {0x1.78a4c80000000p-1, 0x1.3a64c596945eap-2, -0x1.8d0ca31369da2p-58},
    {0x1.767dce4000000p-1, 0x1.404308716a7e4p-2, -0x1.0947b608291adp-56},
    {0x1.745d174000000p-1, 0x1.4618bc31c5ec2p-2, 0x1.fc2decdee2472p-56},
    {0x1.7242880000000p-1, 0x1.4be5f937778a1p-2, -0x1.cb366b633ad24p-58},
    {0x1.702e05c000000p-1, 0x1.51aad874df82dp-2, 0x1.3a27ac19f5b38p-59},
    {0x1.6e1f76c000000p-1, 0x1.5767715355a6cp-2, 0x1.7472db277b34cp-56},
    {0x1.6c16c18000000p-1, 0x1.5d1bdbbd809cap-2, 0x1.a436383a35536p-56},
    {0x1.6a13cd0000000p-1, 0x1.62c82f679c795p-2, 0x1.2e3d7c8efd073p-56},
};

/// Row j: 2^(j/128) = hi + lo.
inline constexpr DD EXP_TABLE[128] = {
    {0x1.0000000000000p+0, 0x0.0p+0},
    {0x1.0163da9fb3335p+0, 0x1.b61299ab8cdb7p-54},
    {0x1.02c9a3e778061p+0, -0x1.19083535b085dp-56},
    {0x1.04315e86e7f85p+0, -0x1.0a31c1977c96ep-54},
    {0x1.059b0d3158574p+0, 0x1.d73e2a475b465p-55},
    {0x1.0706b29ddf6dep+0, -0x1.c91dfe2b13c27p-55},
    {0x1.0874518759bc8p+0, 0x1.186be4bb284ffp-57},
    {0x1.09e3ecac6f383p+0, 0x1.1487818316136p-54},
    {0x1.0b5586cf9890fp+0, 0x1.8a62e4adc610bp-54},
    {0x1.0cc922b7247f7p+0, 0x1.01edc16e24f71p-54},
    {0x1.0e3ec32d3d1a2p+0, 0x1.03a1727c57b53p-59},
    {0x1.0fb66affed31bp+0, -0x1.b9bedc44ebd7bp-57},
    {0x1.11301d0125b51p+0, -0x1.6c51039449b3ap-54},
    {0x1.12abdc06c31ccp+0, -0x1.1b514b36ca5c7p-58},
    {0x1.1429aaea92de0p+0, -0x1.32fbf9af1369ep-54},
    {0x1.15a98c8a58e51p+0, 0x1.2406ab9eeab0ap-55},
    {0x1.172b83c7d517bp+0, -0x1.19041b9d78a76p-55},
    {0x1.18af9388c8deap+0, -0x1.11023d1970f6cp-54},
    {0x1.1a35beb6fcb75p+0, 0x1.e5b4c7b4968e4p-55},
    {0x1.1bbe084045cd4p+0, -0x1.95386352ef607p-54},
    {0x1.1d4873168b9aap+0, 0x1.e016e00a2643cp-54},
    {0x1.1ed5022fcd91dp+0, -0x1.1df98027bb78cp-54},
    {0x1.2063b88628cd6p+0, 0x1.dc775814a8495p-55},
    {0x1.21f49917ddc96p+0, 0x1.2a97e9494a5eep-55},
    {0x1.2387a6e756238p+0, 0x1.9b07eb6c70573p-54},
    {0x1.251ce4fb2a63fp+0, 0x1.ac155bef4f4a4p-55},
    {0x1.26b4565e27cddp+0, 0x1.2bd339940e9d9p-55},
    {0x1.284dfe1f56381p+0, -0x1.a4c3a8c3f0d7ep-54},
    {0x1.29e9df51fdee1p+0, 0x1.612e8afad1255p-55},
    {0x1.2b87fd0dad990p+0, -0x1.10adcd6381aa4p-59},
    {0x1.2d285a6e4030bp+0, 0x1.0024754db41d5p-54},
    {0x1.2ecafa93e2f56p+0, 0x1.1ca0f45d52383p-56},
    {0x1.306fe0a31b715p+0, 0x1.6f46ad23182e4p-55},
    {0x1.32170fc4cd831p+0, 0x1.a9ce78e18047cp-55},
    {0x1.33c08b26416ffp+0, 0x1.32721843659a6p-54},
    {0x1.356c55f929ff1p+0, -0x1.b5cee5c4e4628p-55},
    {0x1.371a7373aa9cbp+0, -0x1.63aeabf42eae2p-54},
    {0x1.38cae6d05d866p+0, -0x1.e958d3c9904bdp-54},
    {0x1.3a7db34e59ff7p+0, -0x1.5e436d661f5e3p-56},
    {0x1.3c32dc313a8e5p+0, -0x1.efff8375d29c3p-54},
    {0x1.3dea64c123422p+0, 0x1.ada0911f09ebcp-55},
    {0x1.3fa4504ac801cp+0, -0x1.7d023f956f9f3p-54},
    {0x1.4160a21f72e2ap+0, -0x1.ef3691c309278p-58},
    {0x1.431f5d950a897p+0, -0x1.1c7dde35f7999p-55},
    {0x1.44e086061892dp+0, 0x1.89b7a04ef80d0p-59},
    {0x1.46a41ed1d0057p+0, 0x1.c944bd1648a76p-54},
    {0x1.486a2b5c13cd0p+0, 0x1.3c1a3b69062f0p-56},
    {0x1.4a32af0d7d3dep+0, 0x1.9cb62f3d1be56p-54},
    {0x1.4bfdad5362a27p+0, 0x1.d4397afec42e2p-56},
    {0x1.4dcb299fddd0dp+0, 0x1.8ecdbbc6a7833p-54},
    {0x1.4f9b2769d2ca7p+0, -0x1.4b309d25957e3p-54},
    {0x1.516daa2cf6642p+0, -0x1.f768569bd93efp-55},
    {0x1.5342b569d4f82p+0, -0x1.07abe1db13cadp-55},
    {0x1.551a4ca5d920fp+0, -0x1.d689cefede59bp-55},
    {0x1.56f4736b527dap+0, 0x1.9bb2c011d93adp-54},
    {0x1.58d12d497c7fdp+0, 0x1.295e15b9a1de8p-55},
    {0x1.5ab07dd485429p+0, 0x1.6324c054647adp-54},
    {0x1.5c9268a5946b7p+0, 0x1.c4b1b816986a2p-60},
    {0x1.5e76f15ad2148p+0, 0x1.ba6f93080e65ep-54},
    {0x1.605e1b976dc09p+0, -0x1.3e2429b56de47p-54},
    {0x1.6247eb03a5585p+0, -0x1.383c17e40b497p-54},
    {0x1.6434634ccc320p+0, -0x1.c483c759d8933p-55},
    {0x1.6623882552225p+0, -0x1.bb60987591c34p-54},
    {0x1.68155d44ca973p+0, 0x1.038ae44f73e65p-57},
    {0x1.6a09e667f3bcdp+0, -0x1.bdd3413b26456p-54},
    {0x1.6c012750bdabfp+0, -0x1.2895667ff0b0dp-56},
    {0x1.6dfb23c651a2fp+0, -0x1.bbe3a683c88abp-57},
    {0x1.6ff7df9519484p+0, -0x1.83c0f25860ef6p-55},
    {0x1.71f75e8ec5f74p+0, -0x1.16e4786887a99p-55},
    {0x1.73f9a48a58174p+0, -0x1.0a8d96c65d53cp-54},
    {0x1.75feb564267c9p+0, -0x1.0245957316dd3p-54},
    {0x1.780694fde5d3fp+0, 0x1.866b80a02162dp-54},
    {0x1.7a11473eb0187p+0, -0x1.41577ee04992fp-55},
    {0x1.7c1ed0130c132p+0, 0x1.f124cd1164dd6p-54},
    {0x1.7e2f336cf4e62p+0, 0x1.05d02ba15797ep-56},
    {0x1.80427543e1a12p+0, -0x1.27c86626d972bp-54},
    {0x1.82589994cce13p+0, -0x1.d4c1dd41532d8p-54},
    {0x1.8471a4623c7adp+0, -0x1.8d684a341cdfbp-55},
    {0x1.868d99b4492edp+0, -0x1.fc6f89bd4f6bap-54},
    {0x1.88ac7d98a6699p+0, 0x1.994c2f37cb53ap-54},
    {0x1.8ace5422aa0dbp+0, 0x1.6e9f156864b27p-54},
    {0x1.8cf3216b5448cp+0, -0x1.0d55e32e9e3aap-56},
    {0x1.8f1ae99157736p+0, 0x1.5cc13a2e3976cp-55},
    {0x1.9145b0b91ffc6p+0, -0x1.dd6792e582524p-54},
    {0x1.93737b0cdc5e5p+0, -0x1.75fc781b57ebcp-57},
    {0x1.95a44cbc8520fp+0, -0x1.64b7c96a5f039p-56},
    {0x1.97d829fde4e50p+0, -0x1.d185b7c1b85d1p-54},
    {0x1.9a0f170ca07bap+0, -0x1.173bd91cee632p-54},
    {0x1.9c49182a3f090p+0, 0x1.c7c46b071f2bep-56},
    {0x1.9e86319e32323p+0, 0x1.824ca78e64c6ep-56},
    {0x1.a0c667b5de565p+0, -0x1.359495d1cd533p-54},
    {0x1.a309bec4a2d33p+0, 0x1.6305c7ddc36abp-54},
    {0x1.a5503b23e255dp+0, -0x1.d2f6edb8d41e1p-54},
    {0x1.a799e1330b358p+0, 0x1.bcb7ecac563c7p-54},
    {0x1.a9e6b5579fdbfp+0, 0x1.0fac90ef7fd31p-54},
    {0x1.ac36bbfd3f37ap+0, -0x1.f9234cae76cd0p-55},
    {0x1.ae89f995ad3adp+0, 0x1.7a1cd345dcc81p-54},
    {0x1.b0e07298db666p+0, -0x1.bdef54c80e425p-54},
    {0x1.b33a2b84f15fbp+0, -0x1.2805e3084d708p-57},
    {0x1.b59728de5593ap+0, -0x1.c71dfbbba6de3p-54},
    {0x1.b7f76f2fb5e47p+0, -0x1.5584f7e54ac3bp-56},
    {0x1.ba5b030a1064ap+0, -0x1.efcd30e54292ep-54},
    {0x1.bcc1e904bc1d2p+0, 0x1.23dd07a2d9e84p-55},
    {0x1.bf2c25bd71e09p+0, -0x1.efdca3f6b9c73p-54},
    {0x1.c199bdd85529cp+0, 0x1.11065895048ddp-55},
    {0x1.c40ab5fffd07ap+0, 0x1.b4537e083c60ap-54},
    {0x1.c67f12e57d14bp+0, 0x1.2884dff483cadp-54},
    {0x1.c8f6d9406e7b5p+0, 0x1.1acbc48805c44p-56},
    {0x1.cb720dcef9069p+0, 0x1.503cbd1e949dbp-56},
    {0x1.cdf0b555dc3fap+0, -0x1.dd83b53829d72p-55},
    {0x1.d072d4a07897cp+0, -0x1.cbc3743797a9cp-54},
    {0x1.d2f87080d89f2p+0, -0x1.d487b719d8578p-54},
    {0x1.d5818dcfba487p+0, 0x1.2ed02d75b3707p-55},
    {0x1.d80e316c98398p+0, -0x1.11ec18beddfe8p-54},
    {0x1.da9e603db3285p+0, 0x1.c2300696db532p-54},
    {0x1.dd321f301b460p+0, 0x1.2da5778f018c3p-54},
    {0x1.dfc97337b9b5fp+0, -0x1.1a5cd4f184b5cp-54},
    {0x1.e264614f5a129p+0, -0x1.7b627817a1496p-54},
    {0x1.e502ee78b3ff6p+0, 0x1.39e8980a9cc8fp-55},
    {0x1.e7a51fbc74c83p+0, 0x1.2d522ca0c8de2p-54},
    {0x1.ea4afa2a490dap+0, -0x1.e9c23179c2893p-54},
    {0x1.ecf482d8e67f1p+0, -0x1.c93f3b411ad8cp-54},
    {0x1.efa1bee615a27p+0, 0x1.dc7f486a4b6b0p-54},
    {0x1.f252b376bba97p+0, 0x1.3a1a5bf0d8e43p-54},
    {0x1.f50765b6e4540p+0, 0x1.9d3e12dd8a18bp-54},
    {0x1.f7bfdad9cbe14p+0, -0x1.dbb12d006350ap-54},
    {0x1.fa7c1819e90d8p+0, 0x1.74853f3a5931ep-55},
    {0x1.fd3c22b8f71f1p+0, 0x1.2eb74966579e7p-57},
};

/// ln x in double-double, for x > 0 finite.
inline DD log_dd(double x) noexcept {
    std::uint64_t ix = bits_of(x);
    int k = 0;
    if (ix < 0x0010000000000000ULL) {            // below the normal range: scale by 2^52 (exact)
        ix = bits_of(x * 0x1p52);
        k = -52;
    }
    // x = 2^k z, z in [LOG_OFF, 2 LOG_OFF); i = interval of z
    const std::uint64_t tmp = ix - LOG_OFF;
    const int i = static_cast<int>((tmp >> 45) & 127U);
    k += static_cast<int>(static_cast<std::int64_t>(tmp) >> 52);
    const double z = double_of(ix - (tmp & (0xFFFULL << 52)));
    const LogEntry& e = LOG_TABLE[i];
    // r = z invc - 1 = rh + rl exactly: zh (26 bits) * invc (27 bits) is exact,
    // and so is its difference from 1 (Sterbenz); zl * invc is rounded once
    // (below 2^-79), and is exact for the interval holding 1 (invc = 1).
    const double zh = double_of(bits_of(z) & 0xFFFFFFFFF8000000ULL);
    const double zl = z - zh;
    const DD r = two_sum(zh * e.invc - 1.0, zl * e.invc);
    const double rh = r.hi;
    // ln(1 + r) = r - r^2/2 + r^3 (1/3 - r/4 + ... + r^6/9), |r| < 2^-8:
    // the tail after r^9 is below 2^-75 |r|. r^2 is formed exactly.
    const DD sq = two_sqr(rh);
    const DD t = two_sum(rh, -0.5 * sq.hi);
    const double r2 = sq.hi, r4 = r2 * r2;
    const double p = ((1.0 / 3.0) + rh * (-1.0 / 4.0)) + r2 * ((1.0 / 5.0) + rh * (-1.0 / 6.0))
                   + r4 * (((1.0 / 7.0) + rh * (-1.0 / 8.0)) + r2 * (1.0 / 9.0));
    const double lp_lo = t.lo + ((r.lo - (0.5 * sq.lo + rh * r.lo)) + rh * r2 * p);
    // ln x = k ln 2 + logc + ln(1 + r); k LN2_HI is exact (|k| < 2^11).
    const double kd = static_cast<double>(k);
    const DD a = two_sum(kd * LN2_HI, e.logc_hi);
    const DD b = two_sum(a.hi, t.hi);
    return two_sum(b.hi, ((a.lo + b.lo) + (kd * LN2_LO + e.logc_lo)) + lp_lo);
}

/// e^(w.hi + w.lo), for -745.2 <= w.hi <= 709.8.
inline double exp_dd(DD w) noexcept {
    // n = nearest integer to w 128/ln 2 (adding and removing 1.5 2^52 rounds
    // to the nearest integer); r = w - n ln 2/128, |r| <= ln 2/256 + 2^-40.
    constexpr double SHIFT = 0x1.8p52;
    const double nd = (w.hi * INV_LN2_N + SHIFT) - SHIFT;
    const std::int64_t n = static_cast<std::int64_t>(nd);
    // n LN2_N_HI is exact (|n| < 2^18) and so is its difference from w.hi (Sterbenz).
    const DD r = two_sum(w.hi - nd * LN2_N_HI, w.lo - nd * LN2_N_LO);
    const double rh = r.hi, r2 = rh * rh;
    // e^r - 1 = rh + B, B = r^2/2 + r^3 (1/3! + r/4! + r^2/5! + r^3/6!) + rl (1 + rh);
    // the tail after r^6 is below 2^-71.
    const double q = ((1.0 / 6.0) + rh * (1.0 / 24.0)) + r2 * ((1.0 / 120.0) + rh * (1.0 / 720.0));
    const double big_b = 0.5 * r2 + (rh * r2 * q + r.lo * (1.0 + rh));
    const DD s = two_sum(rh, big_b);
    // e^w = 2^m 2^(j/128) (1 + s), n = 128 m + j, 0 <= j < 128
    const int j = static_cast<int>(n & 127);
    const std::int64_t m = (n - j) / 128;
    const DD tj = EXP_TABLE[j];
    const DD ps = two_prod(tj.hi, s.hi);
    const DD h = two_sum(tj.hi, ps.hi);
    const double vh = h.hi;                                                      // v = vh + vl
    const double vl = h.lo + ((ps.lo + tj.hi * s.lo) + tj.lo * (1.0 + s.hi));   // v in [0.997, 2.006]
    // v 2^m, rounded once: scaling by a power of 2 is exact for a normal result
    if (m >= -1021 && m <= 1023) return (vh + vl) * pow2(static_cast<int>(m));
    if (m > 1023) return ((vh + vl) * 0x1p1023) * 2.0;    // m = 1024: may overflow to +inf
    // At or below the bottom of the normal range (m in [-1076, -1022]), the
    // result may fall below 2^-1022, where it is a multiple of 2^-1074. With
    // a + b = v 2^(m + 1022) (exact), it is (a + b) 2^-1022 with
    // a + b rounded to a multiple of 2^-52: so 1 + a + b is rounded (once) to a
    // double, then 1 is taken away (exact).
    const double sc = pow2(static_cast<int>(m) + 1022);
    const double a = vh * sc, b = vl * sc;
    if (a >= 1.0) return (a + b) * 0x1p-1022;             // normal after all
    const double t1 = 1.0 + a;
    const double lo1 = ((1.0 - t1) + a) + b;              // (1.0 - t1) + a is exact
    return ((t1 + lo1) - 1.0) * 0x1p-1022;
}

} // namespace pow_detail

/**
 * @brief x^y, the same double on every IEEE 754 platform (error < 0.51 ulp).
 *
 * Domain: x >= 0 (x < 0 or NaN gives NaN, as std::pow does for a non-integer
 * y). Exact special cases: y == 0 or x == 1 gives 1, y == 1 gives x; x == 0
 * gives 0 for y > 0 and +inf for y < 0; +inf follows std::pow. Overflow gives
 * +inf; a result below the normal range is rounded once, to a multiple of 2^-1074.
 */
[[nodiscard]] inline double pow(double x, double y) noexcept {
    using pow_detail::DD;
    if (y == 0.0 || x == 1.0) return 1.0;
    if (y == 1.0) return x;
    if (!(x >= 0.0) || y != y) return std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    if (x == 0.0) return (y > 0.0) ? 0.0 : inf;
    if (x == inf) return (y > 0.0) ? inf : 0.0;
    if (y == inf)  return (x > 1.0) ? inf : 0.0;
    if (y == -inf) return (x > 1.0) ? 0.0 : inf;
    const DD l = pow_detail::log_dd(x);
    const DD yl = pow_detail::two_prod(y, l.hi);
    const DD w = pow_detail::two_sum(yl.hi, yl.lo + y * l.lo);
    if (w.hi > 709.8) return inf;
    if (w.hi < -745.2) return 0.0;
    return pow_detail::exp_dd(w);
}

} // namespace core

#endif // CORE_MATH_H
