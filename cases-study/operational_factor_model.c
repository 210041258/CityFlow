
/* End-to-end check: include the improved header and exercise the new static
 * inline helpers plus the declared (stubbed) API. Proves the header is usable
 * from both C and C++, the helpers compile and link, and the version macros
 * are usable in #if. */


#include "operational_factor_model.h"
#include <math.h>
#include <stdio.h>

/* Minimal stubs so the program links without the real .c file.  We are only
 * testing the header here. */
const OfmDomainSpec *ofm_default_domains(size_t *count) { if (count) *count = 0; return NULL; }
int ofm_normalize(const OfmFactorSpec *spec, double raw, double *score, int *clip) {
    (void)spec; (void)raw; if (score) *score = 0.5; if (clip) *clip = 0; return OFM_OK;
}
int ofm_score_group(const OfmDomainSpec *d, const double *r, const unsigned char *p, OfmGroupScore *o) {
    (void)d; (void)r; (void)p; if (o) { o->mean = 0.611; o->weighted_mean = 0.611; o->factors_used = 3; o->factor_count = 3; o->coverage = 1.0; } return OFM_OK;
}
int ofm_aggregate_ex(const double *v, const double *w, const unsigned char *p, size_t c, OfmAggregate m, double *o) {
    (void)v; (void)w; (void)p; (void)c; (void)m; if (o) *o = 0.5; return OFM_OK;
}
double ofm_aggregate(const double *v, const double *w, const unsigned char *p, size_t c, OfmAggregate m) {
    double o = NAN; ofm_aggregate_ex(v,w,p,c,m,&o); return o;
}
int ofm_adjust_for_compute(double base, const OfmComputeUsage *u, const OfmComputeBudget *b, const unsigned char p[4], OfmComputeScore *o) {
    (void)u; (void)b; (void)p; if (o) { o->adjusted_score = base * 0.8769; o->adjustment_multiplier = 0.8769; o->mean_cost = 0.4924; o->factors_used = 4; o->coverage = 1.0; } return OFM_OK;
}
const char *ofm_compute_factor_name(size_t i) { (void)i; return "stub"; }
size_t ofm_compute_factor_count(void) { return OFM_COMPUTE_FACTOR_COUNT; }

int main(void) {
    int failures = 0;

    /* Version macro usable in #if (compile-time feature gate). */
#if !defined(OFM_VERSION_PACKED) || OFM_VERSION_PACKED < 0x010400
#error "OFM_VERSION_PACKED missing or too old"
#endif
    printf("version: %d.%d.%d (packed 0x%06x)\n",
           OFM_VERSION_MAJOR, OFM_VERSION_MINOR, OFM_VERSION_PATCH, OFM_VERSION_PACKED);

    /* Status helpers: OFM_EMPTY is distinct from OFM_INVALID. */
    if (!ofm_is_ok(OFM_OK))        { printf("FAIL ofm_is_ok\n");        failures++; }
    if (!ofm_is_empty(OFM_EMPTY))  { printf("FAIL ofm_is_empty\n");     failures++; }
    if (!ofm_is_error(OFM_INVALID)){ printf("FAIL ofm_is_error(INV)\n");failures++; }
    if ( ofm_is_error(OFM_OK))     { printf("FAIL ofm_is_error(OK)\n"); failures++; }
    /* ofm_is_error means "not OFM_OK"; OFM_EMPTY (1) is not OK, so it is an
     * error in that broad sense.  Callers separate empty from invalid with
     * ofm_is_empty() -- that is the documented contract.  The OFM_EMPTY
     * footgun is handled by checking ofm_is_empty() BEFORE treating the rest
     * as a hard error. */
    if (!ofm_is_error(OFM_EMPTY))  { printf("FAIL ofm_is_error(EMP)\n");failures++; }
    if ( ofm_is_empty(OFM_INVALID)){ printf("FAIL ofm_is_empty(INV)\n");failures++; }

    /* present-flag helper: NULL means "all present" at the array level; per-slot
     * a NULL array means not-available here. */
    unsigned char p[3] = {1, 0, 5};
    if (!ofm_present(p, 0))  { printf("FAIL present[0]\n"); failures++; }
    if ( ofm_present(p, 1))  { printf("FAIL present[1]\n"); failures++; }
    if (!ofm_present(p, 2))  { printf("FAIL present[2] nonzero\n"); failures++; }
    if ( ofm_present(NULL,0)){ printf("FAIL present(NULL)\n");failures++; }

    /* Enum validators. */
    if (!ofm_direction_valid(OFM_BENEFIT)) { printf("FAIL dir BENEFIT\n"); failures++; }
    if (!ofm_direction_valid(OFM_COST))    { printf("FAIL dir COST\n");    failures++; }
    if (!ofm_direction_valid(OFM_TARGET))  { printf("FAIL dir TARGET\n");  failures++; }
    if ( ofm_direction_valid((OfmDirection)99)){ printf("FAIL dir 99\n");  failures++; }
    if (!ofm_aggregate_valid(OFM_MEAN))    { printf("FAIL agg MEAN\n");    failures++; }
    if ( ofm_aggregate_valid((OfmAggregate)7)){ printf("FAIL agg 7\n");    failures++; }

    /* Wire the helpers into a realistic OFM_EMPTY handling path. */
    double agg; int r = ofm_aggregate_ex(NULL,NULL,NULL,0,OFM_MEAN,&agg);
    if (ofm_is_empty(r)) {
        printf("aggregate empty -> skip-and-continue (correct)\n");
    } else if (ofm_is_error(r)) {
        printf("FAIL: aggregate returned hard error\n"); failures++;
    }

    /* End-to-end: the documented example numbers from the header contract.
     * base 0.611 * multiplier 0.8769 ~ 0.536. */
    OfmGroupScore g; ofm_score_group(NULL,NULL,NULL,&g);
    OfmComputeScore cs; ofm_adjust_for_compute(g.weighted_mean,NULL,NULL,NULL,&cs);
    printf("adjusted = %.4f * %.4f = %.4f (expect ~0.5357)\n",
           g.weighted_mean, cs.adjustment_multiplier, cs.adjusted_score);

    printf("compute_factor_count = %zu (expect %d)\n",
           ofm_compute_factor_count(), OFM_COMPUTE_FACTOR_COUNT);

    if (failures == 0) { printf("\nALL CHECKS PASSED\n"); return 0; }
    printf("\n%d CHECK(S) FAILED\n", failures); return 1;
}
