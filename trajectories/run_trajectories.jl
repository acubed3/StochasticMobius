"""Generate all four trajectory cases for the requested models (RSJ by default)."""
module TrajectoryBatch

include("MobiusTrajectories.jl")

const MODELS = ("RSJ", "ThetaNeuron", "G2")
const CASES = ("deterministic", "additive", "cosine", "sine")

function main(args=ARGS)
    models = isempty(args) ? ["RSJ"] : unique(args)
    all(model -> model in MODELS, models) ||
        throw(ArgumentError("Choose one or more of RSJ, ThetaNeuron, G2."))
    for model in models, channel in CASES
        path = joinpath(@__DIR__, "$(model)_$(channel).toml")
        MobiusTrajectories.run_config(path)
    end
end

end

abspath(PROGRAM_FILE) == (@__FILE__) && TrajectoryBatch.main()
