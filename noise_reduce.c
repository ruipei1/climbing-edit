// Stereo-linked spectral noise reduction. Input is interleaved 48 kHz float PCM
// extracted by audio_cleanup.py. Analysis and rendering use bounded audio buffers.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 2048, HOP = 512, BINS = N / 2 + 1, BANDS = 24, WINDOWS = 12, CHANNELS = 8 };
static const double pi = 3.14159265358979323846;
static const double edges[BANDS + 1] = {0,    40,    70,    100,   140,   190,   260,  350,  470,
                                        630,  840,   1120,  1500,  2000,  2670,  3550, 4750, 6300,
                                        8000, 10000, 12500, 15000, 18000, 21000, 24001};
typedef struct {
    double r, i;
} Complex;
typedef struct {
    double floor[BANDS], wind, bed, voice, mid, high, mid_spread, high_spread, mid_flat, high_flat;
} Profile;
static Complex roots[N / 2], spectra[CHANNELS][N];
static double window[N], frequency[BINS], powers[BINS];
static int reverse[N], band[BINS], widths[BANDS];
static float input[N][CHANNELS], accum[N][CHANNELS], packed[N * CHANNELS];

static double clip(double x) { return fmax(0, fmin(1, x)); }
static double db(double x) { return 10 * log10(fmax(1e-16, x)); }
static int order(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}
static void setup(void) {
    for (int i = 0; i < N; i++) {
        reverse[i] = (reverse[i / 2] >> 1) | ((i & 1) * (N / 2));
        window[i] = sin(pi * i / N);
    }
    for (int k = 0; k < N / 2; k++)
        roots[k] = (Complex){cos(-2 * pi * k / N), sin(-2 * pi * k / N)};
    for (int k = 0; k < BINS; k++) {
        frequency[k] = k * 48000.0 / N;
        int b = 0;
        while (b + 1 < BANDS && frequency[k] >= edges[b + 1])
            b++;
        band[k] = b;
        widths[b]++;
    }
}
static void fft(Complex *x, int inverse) {
    for (int i = 0; i < N; i++)
        if (reverse[i] > i) {
            Complex tmp = x[i];
            x[i] = x[reverse[i]];
            x[reverse[i]] = tmp;
        }
    for (int step = 2; step <= N; step *= 2)
        for (int j = 0; j < step / 2; j++) {
            Complex w = roots[j * (N / step)];
            if (inverse)
                w.i = -w.i;
            for (int a = j; a < N; a += step) {
                int b = a + step / 2;
                Complex u = x[a], v = x[b];
                double r = w.r * v.r - w.i * v.i, i = w.r * v.i + w.i * v.r;
                x[a] = (Complex){u.r + r, u.i + i};
                x[b] = (Complex){u.r - r, u.i - i};
            }
        }
}
static int read_frames(FILE *file, int start, int count, int ch) {
    size_t got = fread(packed, sizeof(float) * ch, count, file);
    for (int i = 0; i < count; i++)
        for (int c = 0; c < ch; c++)
            input[start + i][c] = (i < (int)got) ? packed[i * ch + c] : 0;
    return (int)got;
}
static void spectrum(int ch) {
    memset(powers, 0, sizeof powers);
    for (int c = 0; c < ch; c++) {
        for (int i = 0; i < N; i++)
            spectra[c][i] = (Complex){window[i] * input[i][c], 0};
        fft(spectra[c], 0);
        for (int k = 0; k < BINS; k++) {
            Complex z = spectra[c][k];
            powers[k] += (z.r * z.r + z.i * z.i) * 4.0 / (N * N * ch);
        }
    }
}
static double flatness(int lo, int hi) {
    double logsum = 0, sum = 0;
    for (int k = lo; k < hi; k++) {
        double power = fmax(1e-18, powers[k]);
        sum += power;
        logsum += log(power);
    }
    return exp(logsum / (hi - lo)) / (sum / (hi - lo));
}

// A low voice can have as much bass as a gust. Protect its fundamental when
// the higher harmonics are present and the bass is concentrated at that pitch.
static int voiced_bass(double bass) {
    int peak = 2;
    for (int k = 3; k <= 6; k++)
        if (powers[k] > powers[peak])
            peak = k;
    if (powers[peak] < 1e-14 || powers[peak - 1] + powers[peak] + powers[peak + 1] < 0.8 * bass)
        return 0;
    double left = db(powers[peak - 1]), center = db(powers[peak]), right = db(powers[peak + 1]);
    double curvature = left + right - 2 * center;
    if (curvature >= -0.1)
        return 0;
    double pitch = peak + 0.5 * (left - right) / curvature;
    if (pitch < 3.1 || pitch > 6.7)
        return 0;
    int harmonics = 0;
    for (int h = 2; h <= 6; h++) {
        double value = powers[(int)lround(h * pitch)];
        double valley =
            (powers[(int)lround((h - .5) * pitch)] + powers[(int)lround((h + .5) * pitch)]) * .5;
        if (value > 2.5 * valley && value > .0025 * powers[peak])
            harmonics++;
    }
    return harmonics >= 3;
}
// Lower percentiles estimate the background between syllables. Flatness and
// modulation distinguish sustained airy noise from voiced harmonics and impacts.
static void analyze_block(FILE *file, int ch, Profile *p, int64_t frames) {
    double bands[BANDS][WINDOWS], mids[WINDOWS], highs[WINDOWS], winds[WINDOWS];
    int count = 0;
    for (; count < WINDOWS && frames > 0; count++, frames -= N) {
        int need = frames > N ? N : (int)frames;
        if (read_frames(file, 0, need, ch) != need) {
            fputs("Short PCM input\n", stderr);
            exit(1);
        }
        if (need < N)
            memset(input + need, 0, (N - need) * sizeof input[0]);
        spectrum(ch);
        double energy[BANDS] = {0};
        for (int k = 1; k < BINS; k++)
            energy[band[k]] += powers[k];
        for (int b = 0; b < BANDS; b++)
            bands[b][count] = energy[b];
        double bass = energy[0] + energy[1] + energy[2] + energy[3];
        double mid = 0, high = 0;
        for (int b = 7; b <= 14; b++)
            mid += energy[b];
        for (int b = 15; b <= 20; b++)
            high += energy[b];
        mids[count] = db(mid);
        highs[count] = db(high);
        double sub = energy[0] + energy[1] + energy[2] * 0.6;
        winds[count] = clip((db(bass) - db(mid) + 4) / 14) * clip((db(bass) + 69) / 16) *
                       clip((db(sub) - db(bass) + 13) / 10);
        if (winds[count] > 0 && voiced_bass(bass))
            winds[count] = 0;
        p->mid_flat += flatness(21, 130);
        p->high_flat += flatness(170, 375);
    }
    p->mid_flat /= count;
    p->high_flat /= count;
    qsort(mids, count, sizeof(double), order);
    qsort(highs, count, sizeof(double), order);
    qsort(winds, count, sizeof(double), order);
    int low = count / 5, upper = (count * 4) / 5;
    p->mid = mids[low];
    p->high = highs[low];
    p->mid_spread = mids[upper] - mids[low];
    p->high_spread = highs[upper] - highs[low];
    p->wind = winds[count / 2];
    for (int b = 0; b < BANDS; b++) {
        qsort(bands[b], count, sizeof(double), order);
        p->floor[b] = bands[b][low] / widths[b];
    }
}
static void classify(Profile *p, size_t count) {
    for (size_t i = 0; i < count; i++) {
        double flat_mid = clip((p[i].mid_flat - .21) / .31);
        double flat_high = clip((p[i].high_flat - .25) / .30);
        double mid = flat_mid * clip((p[i].mid + 69) / 16) * clip((9 - p[i].mid_spread) / 6);
        double high = flat_high * clip((p[i].high + 73) / 17) * clip((9 - p[i].high_spread) / 6);
        p[i].bed = fmax(mid, high);
        p[i].voice = clip((p[i].mid_spread - 2) / 9) * clip((p[i].mid + 75) / 18);
    }
    // Require support from another half-second to reject a single hiss or slap.
    double previous = 0;
    for (size_t i = 0; i < count; i++) {
        double current = p[i].bed, next = i + 1 < count ? p[i + 1].bed : previous;
        p[i].bed = fmin(current, fmax(previous, next));
        previous = current;
    }
}
static double mix(double a, double b, double weight) { return a + (b - a) * weight; }
static int render(FILE *in, FILE *out, int ch, int64_t frames, Profile *profile, size_t blocks) {
    memset(input, 0, sizeof input);
    for (int64_t start = HOP - N; start < frames; start += HOP) {
        memmove(input, input + HOP, (N - HOP) * sizeof input[0]);
        int64_t pos = start + N - HOP;
        int need = (int)fmin(HOP, fmax(0, frames - pos));
        if (read_frames(in, N - HOP, need, ch) != need)
            return 0;
        memset(input + N - HOP + need, 0, (HOP - need) * sizeof input[0]);
        spectrum(ch);
        double index = fmax(0, fmin(blocks - 1, (start + N * 0.5) / (N * WINDOWS) - 0.5));
        size_t a = (size_t)index, b = (a + 1 < blocks) ? a + 1 : a;
        double frac = index - a;
        double wind = mix(profile[a].wind, profile[b].wind, frac);
        double bed = mix(profile[a].bed, profile[b].bed, frac);
        double speech = mix(profile[a].voice, profile[b].voice, frac);
        double floor[BANDS], energy[BANDS] = {0};
        for (int j = 0; j < BANDS; j++)
            floor[j] = mix(profile[a].floor[j], profile[b].floor[j], frac);
        for (int k = 1; k < BINS; k++)
            energy[band[k]] += powers[k];
        double foreground = 0, background = 0;
        for (int j = 7; j <= 14; j++) {
            foreground += energy[j];
            background += floor[j] * widths[j];
        }
        speech = fmax(speech, clip((db(foreground) - db(background) - 1) / 8));
        double air_gain = pow(10, -3.5 * fmax(bed, wind) * (1 - speech) / 20);
        double cutoff = 115 + 48 * wind;
        for (int k = 0; k < BINS; k++) {
            double ratio = cutoff / fmax(1, frequency[k]);
            double cube = ratio * ratio * ratio;
            double hp = 1 / sqrt(1 + cube * cube);
            int j = band[k];
            // Reduce persistent bins, give foreground voices and short transients priority.
            double local = energy[j] / widths[j];
            double noise = clip(floor[j] / fmax(1e-16, .70 * powers[k] + .30 * local));
            double mask_db = -10 * bed * noise - 3 * wind / (1 + pow(frequency[k] / 240, 4));
            double gain = air_gain * mix(1, hp, wind) * pow(10, mask_db / 20);
            for (int c = 0; c < ch; c++) {
                spectra[c][k].r *= gain;
                spectra[c][k].i *= gain;
                if (k > 0 && k < N / 2)
                    spectra[c][N - k] = (Complex){spectra[c][k].r, -spectra[c][k].i};
            }
        }
        for (int c = 0; c < ch; c++) {
            fft(spectra[c], 1);
            for (int i = 0; i < N; i++)
                accum[i][c] += (float)(spectra[c][i].r * window[i] / (2 * N));
        }
        if (start >= 0) {
            int n = (int)fmin(HOP, frames - start);
            for (int i = 0; i < n; i++)
                for (int c = 0; c < ch; c++)
                    packed[i * ch + c] = accum[i][c];
            if (fwrite(packed, ch * sizeof(float), n, out) != (size_t)n)
                return 0;
        }
        memmove(accum, accum + HOP, (N - HOP) * sizeof accum[0]);
        memset(accum + N - HOP, 0, HOP * sizeof accum[0]);
    }
    return 1;
}
int main(int argc, char **argv) {
    if (argc != 5)
        return 1;
    FILE *in = fopen(argv[1], "rb");
    int64_t offset = atoll(argv[2]), frames = atoll(argv[3]);
    int ch = atoi(argv[4]);
    if (!in || frames < 1 || offset < 0 || ch < 1 || ch > CHANNELS)
        return 1;
    size_t blocks = (size_t)((frames + WINDOWS * N - 1) / (WINDOWS * N));
    Profile *p = calloc(blocks, sizeof *p);
    if (!p || fseek(in, offset, SEEK_SET))
        return 1;
    setup();
    for (size_t i = 0; i < blocks; i++)
        analyze_block(in, ch, &p[i], frames - (int64_t)i * WINDOWS * N);
    classify(p, blocks);
    int64_t wind = 0, bed = 0;
    for (size_t i = 0; i < blocks; i++) {
        if (p[i].wind < .18)
            p[i].wind = 0;
        if (p[i].bed < .25)
            p[i].bed = 0;
        int64_t n = (int64_t)fmin(WINDOWS * N, frames - (int64_t)i * WINDOWS * N);
        if (p[i].wind > 0)
            wind += n;
        if (p[i].bed > 0)
            bed += n;
    }
    if (wind || bed) {
        // Only this temporary WAV is updated. The overlap-add writer stays behind
        // the reader, preserving the input lookahead, channel layout and RF64 header.
        FILE *out = fopen(argv[1], "r+b");
        if (!out || fseek(out, offset, SEEK_SET) || fseek(in, offset, SEEK_SET) ||
            !render(in, out, ch, frames, p, blocks) || fclose(out))
            return 1;
    }
    printf("%lld %lld\n", (long long)wind, (long long)bed);
    free(p);
    fclose(in);
    return 0;
}
