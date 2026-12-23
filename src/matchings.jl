
"""
    matching_tmaxscale(g)

`tmaxscale` passed to `GraphsMatching.minimum_weight_perfect_matching` for float weights.

GraphsMatching rounds float weights to `Int32` values in `[0, typemax(Int32) / tmaxscale]`
and LEMON solves the matching with C++ `int` arithmetic. The largest intermediate value of LEMON's
primal-dual algorithm is a multiple of the largest weight; this multiple grows with the number of
vertices (measured up to `0.93 * nv(g)` on random instances). The GraphsMatching default
`tmaxscale = 10` therefore overflows on larger or ill-conditioned instances, and an overflow
can return a non-optimal matching.
Scaling with `2 * nv(g)` keeps a safety margin of about 2 over all measured instances,
at the cost of a coarser rounding step of `(max(w) - min(w)) * tmaxscale / typemax(Int32)` per edge.
This bound is empirical, not proven.
"""
matching_tmaxscale(g) = max(10.0, 2.0 * nv(g))

# minimum-weight perfect matching with an overflow-safe scaling for float weights
_minimum_weight_perfect_matching(g, w::AbstractDict{<:Any,<:AbstractFloat}) =
    GraphsMatching.minimum_weight_perfect_matching(g, w; tmaxscale=matching_tmaxscale(g))
_minimum_weight_perfect_matching(g, w) = GraphsMatching.minimum_weight_perfect_matching(g, w)

"""
    MatchingLMO{G}(g::G)

Return an incidence vector v of the edges of `g` which has to be a `Graphs.AbstractGraph`, ordered as `edges(g)` for a minimum-weight matching.

Uses a reduction of the problem to minimum-weight perfect matching:
(see https://homepages.cwi.nl/~schaefer/ftp/pdf/masters-thesis.pdf section 1.5.1).
"""
struct MatchingLMO{G} <: FrankWolfe.LinearMinimizationOracle
    original_graph::G
    extended_graph::G
end

function MatchingLMO(original_graph::G) where {G}
    extended_graph = copy(original_graph)
    nvtx = nv(original_graph)
    add_vertices!(extended_graph, nvtx)
    for edge in edges(original_graph)
        add_edge!(extended_graph, src(edge) + nvtx, dst(edge) + nvtx)
    end
    for i in 1:nvtx
        add_edge!(extended_graph, i, i + nvtx)
    end
    return MatchingLMO{G}(original_graph, extended_graph)
end

function FrankWolfe.compute_extreme_point(
    lmo::MatchingLMO,
    direction::M;
    v=nothing,
    kwargs...,
) where {M}
    N = length(direction)
    if v === nothing
        v = spzeros(Int, N)
    else
        v .= 0
    end
    nvtx = nv(lmo.original_graph)
    w = Dict{edgetype(lmo.original_graph),eltype(direction)}()
    for (i, edge) in enumerate(edges(lmo.original_graph))
        w[edge] = direction[i]
        w[Edge(src(edge) + nvtx, dst(edge) + nvtx)] = direction[i]
    end

    for i in 1:nvtx
        w[Edge(i, i + nvtx)] = 0
    end

    result = _minimum_weight_perfect_matching(lmo.extended_graph, w)

    K = length(result.mate)
    for (i, edge) in enumerate(edges(lmo.original_graph))
        for k in 1:K
            if result.mate[k] == src(edge) && dst(edge) == k
                v[i] = 1
            end
        end
    end
    return v
end

function Boscia.bounded_compute_extreme_point(
    lmo::MatchingLMO,
    direction,
    lb,
    ub,
    int_vars;
    kwargs...,
)
    # any entry i fixed to zero -> use a positive direction, ensuring the edge is not taken
    # any entry i fixed to one with neighbors (u, v) -> use positive direction for all other neighbors of u, of v
    corrected_direction = copy(direction)
    for (idx, edge) in enumerate(edges(lmo.original_graph))
        if ub[idx] ≈ 0
            @assert lb[idx] ≈ 0
            corrected_direction[idx] = 1
        elseif lb[idx] ≈ 1
            @assert ub[idx] ≈ 1
            (vtx1, vtx2) = Tuple(edge)
            # negative cost ensures the edge is taken, since no neighbor will be in the matching
            corrected_direction[idx] = -1
            for (idx2, e2) in enumerate(edges(lmo.original_graph))
                # check if e2 is adjacent to edge
                # we want one of the two nodes to be the same
                if xor(src(e2) in (vtx1, vtx2), dst(e2) in (vtx1, vtx2))
                    # we should not have incompatible edges fixed to one
                    @assert lb[idx2] ≈ 0 "incompatible edges $edge $e2"
                    corrected_direction[idx2] = 1
                end
            end
        end
    end
    v = FrankWolfe.compute_extreme_point(lmo, corrected_direction)
    @debug begin
        for idx in eachindex(direction)
            if ub[idx] ≈ 0
                @assert v[idx] ≈ 0
            elseif lb[idx] ≈ 1
                @assert v[idx] ≈ 1
            end
        end
    end
    return v
end

"""
     Boscia.is_simple_linear_feasible(lmo::MatchingLMO, v)

Checks feasibility inside the fractional matching polytope
"""
function Boscia.is_simple_linear_feasible(lmo::MatchingLMO, v)#checks feasibility inside the fractional matching polytope
    vertex_matching = zeros(Graphs.nv(lmo.original_graph))
    for (idx, edge) in enumerate(edges(lmo.original_graph))
        if v[idx] ≈ 0
            continue
        end
        vtx1, vtx2 = Tuple(edge)
        vertex_matching[vtx1] += v[idx]
        vertex_matching[vtx2] += v[idx]
    end
    # one vertex fractionally matched to multiple edges
    if maximum(vertex_matching) >= 1 + 1e-4
        return false
    end
    return true
end


"""
PerfectMatchingLMO{G}(g::Graphs)

Return the incidence vector of a minimum-weight perfect matching, `v` is ordered as `edges(g)`.
The constructor verifies that the graph admits a perfect matching.
"""
struct PerfectMatchingLMO{G} <: FrankWolfe.LinearMinimizationOracle
    graph::G
    function PerfectMatchingLMO(graph::G) where {G}
        @assert nv(graph) % 2 == 0
        return new{G}(graph)
    end
end

"""
     compute_extreme_point(lmo::PerfectMatchingLMO,direction::M;v=nothing,kwargs...,) where {M}

Computes a minimum weight perfect matching given weight vector v.
"""
function FrankWolfe.compute_extreme_point(
    lmo::PerfectMatchingLMO,
    direction::M;
    v=nothing,
    kwargs...,
) where {M}
    N = length(direction)
    if v === nothing
        v = spzeros(N)
    else
        v .= 0
    end
    iter = collect(Graphs.edges(lmo.graph))
    w = Dict{typeof(iter[1]),typeof(direction[1])}()
    for i in 1:N
        w[iter[i]] = direction[i]
    end

    result = _minimum_weight_perfect_matching(lmo.graph, w)
    K = length(result.mate)
    for i in 1:K
        for j in 1:N
            if (result.mate[i] == src(iter[j]) && dst(iter[j]) == i)
                v[j] = 1
            end
        end
    end
    return v
end

"""
     is_simple_linear_feasible(lmo::PerfectMatchingLMO, v)
     
Computes linear feasibility inside the fractional perfect matching polytope
"""
function Boscia.is_simple_linear_feasible(lmo::PerfectMatchingLMO, v)
    tol = 1e-6

    # nonnegativity
    minimum(v) < -tol && return false

    n = nv(lmo.graph)
    vertex_matching = zeros(n)

    for (idx, edge) in enumerate(edges(lmo.graph))
        abs(v[idx]) ≤ tol && continue

        u, w = Tuple(edge)
        vertex_matching[u] += v[idx]
        vertex_matching[w] += v[idx]
    end

    return all(abs.(vertex_matching .- 1) .≤ tol)
end

"""
     check_feasbility(lmo::PerfectMatchingLMO, lb, ub, int_vars, n)

For the bounded feasibility check we define the following subgraph g'
For every edge e fixed to 1 we mark the vertices of e and add the edge to g'
If two distinct edges mark the same vertex the BLMO is infeasible
Add every edge from the original graph that are not incident to a marked vertex
For every edge e fixed to 0 we do not include e in g'
Compute a min weight perfect matching in this g' or state that none exists
"""
function Boscia.check_feasibility(lmo::PerfectMatchingLMO, lb, ub, int_vars, n)

    num_nodes = nv(lmo.graph)
    num_edges = n
    old_edges = collect(edges(lmo.graph))
    Graphnew = SimpleGraph(num_nodes)
    marked = falses(num_nodes)
    # fixed edges
    count = falses(num_edges)
    for i in 1:length(int_vars)
        count[int_vars[i]] = true
        if lb[i] ≈ 1
            u, v = Tuple(old_edges[int_vars[i]])
            if marked[u] || marked[v]
                return false
            end
            marked[u] = true
            marked[v] = true
            add_edge!(Graphnew, u, v)
        end
    end
    # free edges
    int_var_counter = 1
    for i in 1:num_edges
        if count[i]
            if ub[int_var_counter] ≈ 0
                int_var_counter += 1
                continue
            end
            int_var_counter += 1
        end
        u, v = Tuple(old_edges[i])
        if !marked[u] && !marked[v]
            add_edge!(Graphnew, u, v)
        end
    end
    #Check if the resulting graph admits a perfect matching
    w = Dict{typeof(old_edges[1]),Float64}()
    for i in 1:num_edges
        e = old_edges[i]
        if has_edge(Graphnew, src(e), dst(e))
            w[e] = 1.0
        end
    end
    result = _minimum_weight_perfect_matching(Graphnew, w)
    if result.weight == (num_nodes) / 2
        return true
    end
    return false
end

"""
     bounded_compute_extreme_point(lmo::PerfectMatchingLMO,direction,lb,ub,int_vars;kwargs...,)

Computes a bounded extreme point from the matching polytope.
For the bounded LMO we define the following subgraph g':
For every edge e fixed to 1 we mark the vertices of e and add the edge to g'.
Add every edge from the original graph that are not incident to a marked vertex.
For every edge e fixed to 0 we do not include e in g'.
Compute a min weight perfect matching in this g'.
"""
function Boscia.bounded_compute_extreme_point(
    lmo::PerfectMatchingLMO,
    direction,
    lb,
    ub,
    int_vars;
    kwargs...,
)

    n = nv(lmo.graph)
    m = length(direction)

    old_edges = collect(edges(lmo.graph))
    output = zeros(m)

    Graphnew = SimpleGraph(n)
    marked = falses(n)

    # fixed edges
    count = falses(m)
    for i in 1:length(int_vars)
        count[int_vars[i]] = true

        if lb[i] ≈ 1
            u, v = Tuple(old_edges[int_vars[i]])
            marked[u] = true
            marked[v] = true
            add_edge!(Graphnew, u, v)
            output[int_vars[i]] = 1
        end
    end

    # free edges
    int_var_counter = 1
    for i in 1:m
        if count[i]
            if ub[int_var_counter] ≈ 0
                int_var_counter += 1
                continue
            end

            int_var_counter += 1
        end

        u, v = Tuple(old_edges[i])

        if !marked[u] && !marked[v]
            add_edge!(Graphnew, u, v)
        end
    end

    #define the weights
    # weights
    w = Dict{typeof(old_edges[1]),typeof(direction[1])}()

    for i in 1:m
        e = old_edges[i]

        if has_edge(Graphnew, src(e), dst(e))
            w[e] = direction[i]
        end
    end

    result = _minimum_weight_perfect_matching(Graphnew, w)

    # recover
    for j in 1:m
        u, v = Tuple(old_edges[j])

        if result.mate[u] == v
            output[j] = 1
        end
    end

    return output
end
