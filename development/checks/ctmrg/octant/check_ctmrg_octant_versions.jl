# The versions of the octant CTMRG next to each other: the three face projectors of CTMRG3DOctant (lead, sigma weighted, unweighted), the projectors from the full cube of eight octants, and the octant
# without cube symmetry, which should give the same as lead. All run at the same (χenv, χpeps) on the same PEPOs with run_ctmrg.jl; that set is small because of the cost of the full cube.

# ======================================================================================================================
# Settings (a Hortense job may pass CE_CHECK_MODEL, CE_CHECK_DIMS, CE_CHECK_BETAS and CE_CHECK_CASES)
# ======================================================================================================================
const SETTINGS = (
    "CE_TASK" => "checks/ctmrg/check_ctmrg_octant_versions",
    "CE_MODEL" => get(ENV, "CE_CHECK_MODEL", "tfim_g0"),           # tfim_g0 (exact PEPO) or tfim_g4.5
    "CE_DIMS" => get(ENV, "CE_CHECK_DIMS", "6_3"),                 # chienv_chipeps
    "CE_BETAS" => get(ENV, "CE_CHECK_BETAS", "spread"),            # spread: the β of the comparison of the algorithms
    "CE_CASES" => get(ENV, "CE_CHECK_CASES", "octantleadweighted+octantsigmaweighted+octantunweighted+octantgeneral+octantfull"),
)
# ======================================================================================================================

foreach(((name, value),) -> ENV[name] = value, SETTINGS)
include(joinpath(@__DIR__, "..", "..", "..", "comparing_algorithms", "run_ctmrg.jl"))
