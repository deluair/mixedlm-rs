#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { double mean, group, residual, ll; } Fit;

static double reduce(const double *v) {
    double a = (v[0]+v[2])+(v[4]+v[6]);
    double b = (v[1]+v[3])+(v[5]+v[7]);
    return a+b;
}

static inline __attribute__((always_inline)) Fit reml(const double *y, size_t n, size_t m) {
    double mean = 0, between = 0, within = 0;
    size_t groups = n / m;
    for (size_t i = 0; i < groups; ++i) {
        const double *row = y + i*m;
        double sums[8] = {0}, squares[8] = {0}, origin = row[0];
        size_t k = m - (m-1)%8;
        for (size_t a = 1; a < k; a += 8)
            for (size_t j = 0; j < 8; ++j) {
                double d = row[a+j] - origin;
                sums[j] += d;
                squares[j] += d*d;
            }
        double sum = reduce(sums), ss = reduce(squares);
        for (size_t j = k; j < m; ++j) {
            double d = row[j] - origin;
            sum += d;
            ss += d*d;
        }
        double offset = sum/m, avg = origin+offset;
        if (m > 256) {
            ss = 0;
            for (size_t j = 0; j < m; ++j) {
                double d = (row[j]-origin)-offset;
                ss += d*d;
            }
        } else ss -= offset*sum;
        within += ss;
        double delta = avg - mean;
        mean += delta / (i+1);
        between += delta*(avg-mean);
    }
    double dw = n-groups, db = groups-1;
    double residual = within/dw, total = m*between/db;
    if (total <= residual) total = residual = (within+m*between)/(dw+db);
    double ll = -0.5*((dw+db)*(1+log(2*acos(-1)))+dw*log(residual)+db*log(total)+log(n));
    return (Fit){mean,(total-residual)/m,residual,ll};
}

int main(void) {
    FILE *f = fopen("panel.csv","r");
    char line[256];
    if (!f || !fgets(line,sizeof line,f)) return 1;
    size_t cap = 4096, n = 0, start = 0, width = 0;
    double *y = malloc(cap*sizeof *y);
    long prev = 0;
    while (fgets(line,sizeof line,f)) {
        char *p;
        long day = strtol(line,&p,10);
        if (*p++ != ',' || day < prev) return 1;
        if (day != prev) {
            if (n && !width) width = n;
            if (n-start != width) return 1;
            start = n;
            prev = day;
        }
        if (n == cap) y = realloc(y,(cap*=2)*sizeof *y);
        if (!y) return 1;
        char *end;
        y[n++] = strtod(p,&end);
        if (end == p || *end != '\n') return 1;
    }
    fclose(f);
    if (width < 2 || n-start != width) return 1;
    struct timespec a,b;
    clock_gettime(CLOCK_MONOTONIC,&a);
    Fit fit;
    // Same specialization of short, full eight-lane runs as Rust.
    switch (width) {
#define SHORT(k) case 1+8*(k): fit = reml(y,n,1+8*(k)); break
        SHORT(1); SHORT(2); SHORT(3); SHORT(4);
        SHORT(5); SHORT(6); SHORT(7); SHORT(8);
#undef SHORT
        default: fit = reml(y,n,width);
    }
    clock_gettime(CLOCK_MONOTONIC,&b);
    printf("%.17g %.17g %.17g %.17g %.17g\n",1e3*(b.tv_sec-a.tv_sec)+1e-6*(b.tv_nsec-a.tv_nsec),
           fit.mean,fit.group,fit.residual,fit.ll/n);
    free(y);
    return !isfinite(fit.ll);
}
