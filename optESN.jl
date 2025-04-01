# Main script for the optimization of the ESN model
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

"""
    get_parse()
    Parse the arguments for the optimization of the ESN model
"""
function get_parse()
    s = ArgParseSettings()

    @add_arg_table! s begin
        "--Wtype"
            help = "Type of connectivity matrix"
            range_tester = in(["Uniform","ER"])
            arg_type = String
            required = true

        "--ESNtype"
            help = "ESN model"
            range_tester = in(["ESNVanilla","ESNLeaky","ESNLeakyOffset"])
            arg_type = String
            required = true
    end
    return parse_args(ARGS, s)
end

"""
    build_hyparam(allhyparam::Tuple{Vector{Int64}, Vararg{Vector{Float64}}},ESNtype::Symbol)
    Build the hyperparameters for the ESN model.
# Arguments:
- allhyparam: Tuple with the hyperparameters
- ESNtype: ESN model
# Output:
- hyparam: hyperparameters for the ESN model
"""
function build_hyparam(allhyparam::Tuple{Vector{Int64}, Vararg{Vector{Float64}}},ESNtype::Symbol)
    if ESNtype == :ESNVanilla
        return collect(Iterators.product(allhyparam[1:5]...))
    elseif ESNtype == :ESNLeaky
        return collect(Iterators.product(allhyparam[1:6]...))
    elseif ESNtype == :ESNLeakyOffset
        return collect(Iterators.product(allhyparam[1:7]...))
    else
        error("ESNtype must be either :ESNVanilla, :ESNLeaky or :ESNLeakyOffset")
    end
end


"""
    param_scanning(metric::Common.Metric,Nwtr::Int64,washout::Int64,Nval::Int64,Wtype::Symbol,ESNtype::Symbol,systems_list,number_systems,p_list,hyparam)
    Grid search of the hyperparameters for the ESN model.
    The function returns the indices of the hyperparameters that minimize the metric.
# Arguments:
- metric: metric for the validation
- Nwtr: number of training points
- washout: washout for the training
- Nval: number of validation points
- Wtype: type of the connectivity matrix
- ESNtype: ESN model
- systems_list: list of the systems in alphabetic order
- number_systems: number of systems
- p_list: list of the hyperparameters p
- hyparam: hyperparameters for the ESN model
# Output:
- ind_list: indices of the hyperparameters that minimize the metric
"""
function param_scanning(metric::Common.Metric,Nwtr::Int64,washout::Int64,Nval::Int64,Wtype::Symbol,ESNtype::Symbol,systems_list,number_systems,p_list,hyparam)
    error_ = Vector{Float64}(undef,length(hyparam))
    ind_list = Vector{Int64}(undef,number_systems) #list of the indices for the tuples of hyparam
    for i=1:number_systems
        p = p_list[i]
        u::Matrix{Float64} = npzread("$folder_in/$(systems_list[i])_sols_train.npy")
        yin = u[2:Nwtr+Nval+1,:] #We define the target as predicting one time step.
        j = 1
        for tupla in hyparam
            esn = ESNmodule.build_ESNModel(tupla,p,Wtype,ESNtype) #RC model
            weights, x0 = ESNmodule.train(esn,u[1:Nwtr,:],yin[1:Nwtr,:],Nwtr,washout)
            ytest = ESNmodule.pred_closedloop(esn,u[Nwtr+1,:],weights,x0,Nval)
            error_[j] = Common.metric_val(metric,yin[Nwtr+1:Nwtr+Nval,:],ytest,Nval)
            j += 1
        end
        error_[ isnan.(error_)] .= Inf #To filter the NaN's
        ind_list[i] = argmin(error_)
    end
    return ind_list
end



"""
    main()
    Main function for the optimization of the ESN model
"""
function main()
    # Dataset
    p_list = npzread("$folder_in/dimension_list.npy")

    systems_list = String[] #List of the systems in alphabetic order
    open("$folder_in/systems_list.txt", "r") do f
        for ln in eachline(f)
            push!(systems_list,ln)
        end
    end
    number_systems = length(systems_list)

    args = get_parse()
    # Training and validation hyperparameters
    Nval = 5000
    washout = 1000
    Ntrain = 5000
    Nwtr = Ntrain+washout

    # ESN hyperparameters
    Wtype = Symbol(args["Wtype"])
    model_name = args["ESNtype"] # ESN model
    ESNtype = Symbol(model_name)
    Nr_ = [500] #Number of neurons
    D_ = [0.1] #Density of the reservoir matrix for the Erdos-Renyi case
    ρ_ = [0.8,0.85,0.9,0.95,1.0,1.05,1.1,1.15,1.2] #Spectral radius of the connectivity matrix
    g_ = collect(range(0.1,1.0,step=0.1)) #Input strength
    λ_ = [1e-1,1e-4,1e-7,1e-10,1e-13] #Regularization hyperparameter
    ϵ_ = collect(range(0.1,1.0,step=0.1)) #Leaking rate
    b_ = [1e-1,1e-3,1e-5] #Offset strength
    metric = Common.Metric_Wass(); #metric of the validation
    allhyparam = (Nr_,D_,ρ_,g_,λ_,ϵ_,b_)
    hyparam = build_hyparam(allhyparam,ESNtype)

    #Optimization
    dm_list = param_scanning(metric,Nwtr,washout,Nval,Wtype,ESNtype,systems_list,number_systems,p_list,hyparam)
    npzwrite("$folder_out/Numerics/dm_list_$(metric.name)_$(model_name)_$(string(Wtype))_Ntrain$(Ntrain)_Nval$(Nval).npy",dm_list)

end 


main()