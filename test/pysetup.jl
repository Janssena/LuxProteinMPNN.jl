import Pkg

# Task 1.1: Anchor PyCall correctly using @__DIR__ anchors.
const PY_BIN = abspath(joinpath(@__DIR__, "..", "reference", "ProteinMPNN", ".venv", "bin", "python"))
ENV["PYTHON"] = PY_BIN

using PyCall

if abspath(PyCall.python) != PY_BIN
    @info "PyCall binary mismatch (Current: $(PyCall.python) vs Target: $(PY_BIN)). Rebuilding..."
    Pkg.build("PyCall")
    # PyCall requires a session restart to load the newly built library if already loaded in memory.
    error("PyCall has been successfully rebuilt to point to $(PY_BIN). Please restart your Julia process.")
end

# Task 1.2: Automatically append reference/ProteinMPNN to sys path dynamically.
let sys = pyimport("sys")
    ref_dir = abspath(joinpath(@__DIR__, "..", "reference", "ProteinMPNN"))
    if !(ref_dir in sys.path)
        pushfirst!(PyVector(sys."path"), ref_dir)
    end
end