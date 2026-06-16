using Pkg
Pkg.activate(".")  # Activates the environment in the current directory
include("src/esnmodule.jl")
include("src/common.jl")
import .ESNmodule 
import .Common 
using NPZ # For loading data
using ArgParse
const folder_in = "data"
const folder_out = "output"

function get_parse()
    s = ArgParseSettings()

    @add_arg_table! s begin
        "--task"
            help = "Type of task"
            range_tester = in(["Memory","Memoryless"])
            arg_type = String
            required = true
    end
    return parse_args(ARGS, s)
end

function main()
    args = get_parse()
    n_trajectories = 100
    washout = 5000
    Ntrain = 10000
    Ntest = 5000
    systems_list = String[] #List of the systems in alphabetic order
    open("$folder_in/systems_list.txt", "r") do f
        for ln in eachline(f)
            push!(systems_list,ln)
        end
    end
    number_systems = length(systems_list)
    Nwtr = washout+Ntrain

    if args["task"] == "Memory"
        p_list = ones(Int64,length(systems_list))
    elseif args["task"] == "Memoryless"
        p_list = npzread("$folder_in/dimension_list.npy")
    else 
        error("Task not recognized. Please choose between 'Memory' and 'Memoryless'.")
    end

    Wass_ref = Matrix{Float64}(undef,n_trajectories,number_systems)
    for i = 1:number_systems
        yin = npzread("$folder_in/$(systems_list[i])_sols_test.npy")[Nwtr+1:Nwtr+Ntest,1:p_list[i]]
        for l=1:n_trajectories
            ytest = npzread("$folder_in/$(systems_list[i])_sols_traj_$(l-1).npy")[:,1:p_list[i]]
            Wass_ref[l,i] = Common.metric_val(Common.Metric_Wass(),yin,ytest,Ntest)
        end
    end

    npzwrite("$folder_out/Numerics/climate_Ref_$(args["task"]).npy",Wass_ref)
end

main()

