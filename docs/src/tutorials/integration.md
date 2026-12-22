# Integration


This part of documentation covers integration of scalar functions defined on manifolds $f \colon \mathcal{M} \to ℝ$:

``` math
\int_{\mathcal M} f(p) \mathrm{d}p
```

The basic concepts are derived from geometric measure theory.
In principle, there are many ways in which a manifold can be equipped with a measure that can be later used to define an integral.
One of the most popular ways is based on pushing the Lebesgue measure on a tangent space through the exponential map.
Any other suitable atlas could be used, not just the one defined by normal coordinates, though each one requires different volume density corrections due to the Jacobian determinant of the pushforward.
`Manifolds.jl` provides the function [`volume_density`](@ref) that calculates that quantity, denoted $\theta_p(X)$.
See for example [LeBrigantPuechmorel:2019](@cite), Definition 11, for a precise description using Jacobi fields.

While many sources define volume density as a function of two points, `Manifolds.jl` decided to use the more general point-tangent vector formulation. The two-points variant can be implemented as

``` julia
using Manifolds
volume_density_two_points(M::AbstractManifold, p, q) = volume_density(M, p, log(M, p, q))
```

    volume_density_two_points (generic function with 1 method)

The simplest way of integrating a function on a compact manifold is through a [Monte Carlo integrator](https://en.wikipedia.org/wiki/Monte_Carlo_integration).
A simple variant can be implemented as follows (assuming uniform distribution of `rand`):

``` julia
using LinearAlgebra, Distributions, SpecialFunctions, Random
function simple_mc_integrate(M::AbstractManifold, f; N::Int = 1000, rng = Random.default_rng())
    V = manifold_volume(M)
    total = 0.0
    q = rand(rng, M)
    for i in 1:N
        total += f(M, q)
        rand!(rng, M, q)
    end
    return V * total / N
end
```

    simple_mc_integrate (generic function with 1 method)

We used the function [`manifold_volume`](@ref) to get the volume of the set over which the integration is performed, as described in the linked Wikipedia article.

## Partition-of-unity quadrature

One way to compute a quadrature is through charts from an atlas that cover (possibly multiple ones with an overlap) the entire manifold.
This way we can either design quadratures with fixed points, or utilize adaptive Euclidean quadratures.

Let $\varphi_i: U_i \to \mathbb R^d$ be charts on a $d$-dimensional compact Riemannian manifold. In each chart choose a bounded coordinate box $B_i$ whose image under $\varphi_i^{-1}$ lies within the chart. Choose nonnegative bumps $b_i$ supported in those images, with $\sum_j b_j(p)>0$ everywhere on the manifold. Then $\chi_i(p)=b_i(p)/\sum_j b_j(p)$ form a partition of unity. The normalizing sum counts each point once in the integral, even when several patches overlap.

``` math
\int_{\mathcal M} f\,\mathrm dV
= \sum_i \int_{B_i} f(\varphi_i^{-1}(a))\,
\chi_i(\varphi_i^{-1}(a))\,\sqrt{\det g_i(a)}\,\mathrm da.
```

Here $g_i$ is the matrix of the metric in chart $i$, and [`log_local_metric_density`](@ref) computes the logarithm of its volume factor. Applying a Euclidean rule with nodes $a_{ik}$ and weights $v_{ik}$ yields manifold nodes $p_{ik}=\varphi_i^{-1}(a_{ik})$ with weights $v_{ik}\chi_i(p_{ik})\sqrt{\det g_i(a_{ik})}$. [`partition_of_unity_quadrature`](@ref) collects these points and weights into a [`ManifoldQuadrature`](@ref), which can be reused in repeated calls to [`integrate`](@ref).

This example uses tensor products of the $n$-node Gauss–Legendre rule on $[-L,L]$, with nodes and weights on $[-1,1]$ computed by [FastGaussQuadrature.jl](https://juliaapproximation.github.io/FastGaussQuadrature.jl/stable/), and a smooth cutoff $\eta(s)=e^{-1/s}$ for $s>0$ with $\eta(s)=0$ for $s\le 0$. The bump callbacks can be evaluated directly on the manifold, including at the poles of the stereographic charts.

``` julia
using FastGaussQuadrature: gausslegendre

smooth_cutoff(s) = s > 0 ? exp(-inv(s)) : zero(s)
north_sphere_bump(p) = smooth_cutoff(0.5 + p[1])
south_sphere_bump(p) = smooth_cutoff(0.5 - p[1])

function gauss_box_patch(index, L, d, n, bump)
    x, w = gausslegendre(n)
    coordinates = vec([collect(a) for a in Iterators.product(ntuple(_ -> L .* x, d)...)])
    weights = vec([prod(v) for v in Iterators.product(ntuple(_ -> L .* w, d)...)])
    return ChartQuadraturePatch(index, bump, coordinates, weights)
end

function sphere_quadrature(M, n)
    d = manifold_dimension(M)
    north = gauss_box_patch(:north, sqrt(3), d, n, north_sphere_bump)
    south = gauss_box_patch(:south, sqrt(3), d, n, south_sphere_bump)
    return partition_of_unity_quadrature(M, StereographicAtlas(), (north, south))
end

sphere = Sphere(2)
sphere_rule = sphere_quadrature(sphere, 64)
integrate(sphere, _ -> 1, sphere_rule), integrate(sphere, p -> p[1]^2, sphere_rule)
```

    (12.566374666380044, 4.188789403114739)

In `StereographicAtlas`, the north chart has $p_1=(1-\|a\|^2)/(1+\|a\|^2)$, with the opposite sign in the south chart. The bump $\eta(1/2\pm p_1)$ is positive precisely where $\|a\|<\sqrt{3}$ in its own chart, so $[-\sqrt{3},\sqrt{3}]^d$ contains its support. The two positive regions cover the sphere and overlap across $|p_1|<1/2$. The volume density in either chart is $(2/(1+\|a\|^2))^d$. For $S^2$ the two integrals above have exact values $4\pi$ and $4\pi/3$.

### Adaptive integration in the charts

Instead of fixing the nodes in advance, [`PartitionOfUnityIntegral`](@ref) solves the integral over each box in a chart with an algorithm from Integrals.jl. Its [`ChartBoxPatch`](@ref)es supply the corners of the same two-dimensional boxes, and `HCubatureJL()` chooses the nodes by subdividing each box. `QuadGKJL()` is an option for a one-dimensional chart with scalar corners. [Integrals.jl numerical integration tutorial](https://docs.sciml.ai/Integrals/dev/tutorials/numerical_integrals/)

``` julia
using Integrals: HCubatureJL

lower, upper = fill(-sqrt(3), 2), fill(sqrt(3), 2)
north = ChartBoxPatch(:north, north_sphere_bump, lower, upper)
south = ChartBoxPatch(:south, south_sphere_bump, lower, upper)
sphere_integral = PartitionOfUnityIntegral(StereographicAtlas(), (north, south), HCubatureJL())

adaptive_volume = integrate(sphere, _ -> 1, sphere_integral; abstol = 1.0e-7, reltol = 1.0e-8)
adaptive_moment = integrate(sphere, p -> p[1]^2, sphere_integral; abstol = 1.0e-7, reltol = 1.0e-8)
adaptive_volume, adaptive_moment
```

    (12.566370613943795, 4.188790204461273)

The solver receives its tolerances separately for each patch. For integrands with cancellation across patches, choose an absolute tolerance per patch based on the desired absolute accuracy of the sum.

### Integrating a gradient-enhanced surrogate

If the gradient of the integrand is available, we can fit a surrogate to function values and gradients at a few points and integrate the surrogate instead of the integrand. Gradient-enhanced Kriging (GEK) from [Surrogates.jl](https://docs.sciml.ai/Surrogates/stable/) fits functions on boxes in $\mathbb R^d$. We therefore fit one surrogate $s_i$ to the pullback $f\circ\varphi_i^{-1}$ on each box $B_i$ and combine them with the partition of unity:

``` math
\tilde f(p) = \sum_i \chi_i(p)\, s_i(\varphi_i(p)).
```

The integral of $\tilde f$ is the partition-of-unity formula with $s_i$ in place of $f\circ\varphi_i^{-1}$. Evaluating $\tilde f$ does not evaluate $f$, so we integrate it with a fine chart rule.

GEK needs the partial derivatives of the pullback in chart coordinates. By the chain rule, $\partial_k(f\circ\varphi_i^{-1})(a)=\langle\operatorname{grad} f(p),\partial_k\rangle_p$, where $p=\varphi_i^{-1}(a)$ and $\partial_k$ is the $k$th vector of the basis induced by the chart. If $c$ holds the coefficients of $\operatorname{grad} f(p)$ in that basis, these derivatives are the entries of $g_i(a)c$. Multiplying by $g_i(a)$ turns the gradient back into the differential $\mathrm df(p)$, which is the reverse of the step $\operatorname{grad} f(p)=g_i(a)^{-1}\nabla(f\circ\varphi_i^{-1})(a)$ that defines the Riemannian gradient in a chart. When $f$ is the restriction of a function on the embedding space, [`riemannian_gradient`](@extref%20%60ManifoldDiff.riemannian_gradient-Tuple%7BAbstractManifold,%20Any,%20Any%7D%60) converts its Euclidean gradient to the Riemannian gradient. On the sphere with the induced metric, this is the projection onto the tangent space. For an isometric embedding, the derivatives are also the inner products of the Euclidean gradient with the vectors $\partial_k$ in the embedding.

Each chart draws Sobol points in its box and keeps those where its bump is positive, since the surrogate contributes to the integral only there. Only these points are evaluated.

``` julia
using Surrogates: GEK, SobolSample, sample

function chart_samples(M, A, patch, n)
    coordinates = sample(n, patch.lower, patch.upper, SobolSample())
    return filter(a -> patch.bump(get_point(M, A, patch.i, collect(a))) > 0, coordinates)
end

# concentrated log-likelihood of the correlation scale, as maximized by Surrogates.jl
function gek_log_likelihood(s)
    s.sigma > 0 || return -Inf
    return -length(s.y) / 2 * log(s.sigma) - logdet(s.R_fact) / 2
end

function chart_gek(
        M, A, patch, coordinates, f, euclidean_gradient;
        scales = exp10.(range(-1, 2.5; length = 36))
    )
    B = induced_basis(M, A, patch.i)
    values, gradients = Float64[], Float64[]
    for a in coordinates
        c = collect(a)
        p = get_point(M, A, patch.i, c)
        X = riemannian_gradient(M, p, euclidean_gradient(p))
        push!(values, f(p))
        append!(gradients, local_metric(M, A, patch.i, c) * get_coordinates(M, p, X, B))
    end
    y = vcat(values, gradients) # values first, then the partial derivatives grouped by point
    fits = (GEK(coordinates, y, patch.lower, patch.upper; theta = fill(θ, length(patch.lower))) for θ in scales)
    return argmax(gek_log_likelihood, fits)
end

function blend_surrogates(M, A, patches, surrogates)
    return function (p)
        bumps = map(patch -> patch.bump(p), patches)
        value = sum(zip(patches, surrogates, bumps)) do (patch, s, b)
            return iszero(b) ? zero(b) : b * s(get_parameters(M, A, patch.i, p))
        end
        return value / sum(bumps)
    end
end

sphere_patches = (north, south)
fine_rule = sphere_quadrature(sphere, 160)
samples = map(patch -> chart_samples(sphere, StereographicAtlas(), patch, 128), sphere_patches)
surrogates = map(sphere_patches, samples) do patch, a
    return chart_gek(sphere, StereographicAtlas(), patch, a, p -> p[1]^2, p -> [2p[1], 0, 0])
end
surrogate = blend_surrogates(sphere, StereographicAtlas(), sphere_patches, surrogates)
sum(length, samples), integrate(sphere, surrogate, fine_rule) - 4π / 3
```

    (200, -1.1172110054857853e-6)

Here 200 evaluations of $p_1^2$ and its gradient give the integral $4\pi/3$ with an error of about $10^{-6}$. Each surrogate uses the Gaussian correlation $\exp(-\theta\lVert a-a'\rVert^2)$ with one scale $\theta$ for all coordinates, because stereographic charts are conformal. Among the scales on a logarithmic grid, `chart_gek` picks the one with the largest likelihood of the observations. Every candidate requires a factorization of a dense matrix with $N(d+1)$ rows for $N$ points in the chart, so the grid has only 36 points. Without a given `theta`, `GEK` would instead search for one scale per coordinate from several random starting points. That search takes thousands of factorizations, and for the sphere it ends at nearly equal scales.

### Convergence on the sphere

A spherical $t$-design uses equal weights $4\pi/N$ and integrates all restrictions of polynomials in three variables of degree at most $t$ exactly on $S^2$. The experiment below uses published antipodal designs with $N\simeq t^2/2$. Following An and Chen’s comparison across smoothness classes, we use a smooth peak and a function with a cusp at a point. Both have known integrals since $z=u^\mathsf{T}p$ has surface measure $2\pi\,\mathrm dz$ for a unit vector $u$. Beentjes also compares chart-based product quadrature with sphere-specific rules. [An and Chen, *Numerical Integration over the Unit Sphere by using spherical t-design*](https://arxiv.org/pdf/1611.02785) · [Beentjes, *Quadrature on a Spherical Surface*](https://cbeentjes.github.io/files/Ramblings/QuadratureSphere.pdf) · [Womersley’s antipodal spherical designs](https://web.maths.unsw.edu.au/~rsw/Sphere/EffSphDes/ss.html)

We plot absolute error against the number of integrand evaluations. Each Monte Carlo point is the root-mean-square error over 64 seeded repetitions with the same per-repetition budget as the corresponding $t$-design. For uniform independent samples and finite integrand variance, the Monte Carlo root-mean-square error is $\operatorname{vol}(\mathcal M)\sqrt{\operatorname{Var}(f)/N}$. The partition-of-unity budget counts only nodes with nonzero weight, since [`partition_of_unity_quadrature`](@ref) drops the others. The GEK budget counts the Sobol points kept in both charts, and each of its evaluations also returns the gradient. The comparison measures convergence per evaluation and excludes rule construction and surrogate fitting.

``` julia
using Downloads, Printf, Statistics
import CairoMakie as Makie

function spherical_design(t, N, directory)
    file = @sprintf("ss%03d.%05d", t, N)
    path = joinpath(directory, file)
    if !isfile(path)
        base = "https://web.maths.unsw.edu.au/~rsw/Sphere/Points/SS/SS31-Mar-2016/"
        Downloads.download(base * file, path; timeout = 30)
    end
    points = [parse.(Float64, split(line)) for line in eachline(path)]
    @assert length(points) == N && all(p -> length(p) == 3 && norm(p) ≈ 1, points)
    return points
end

u = normalize([1.0, 2.0, 3.0])
functions = (p -> exp(8 * (dot(u, p) - 1)), p -> sqrt(max(0, 1 - dot(u, p))))
euclidean_gradients = (p -> 8 * exp(8 * (dot(u, p) - 1)) * u, p -> -u / (2 * sqrt(max(0, 1 - dot(u, p)))))
exact = (π / 4 * (1 - exp(-16)), 8sqrt(2) * π / 3)
design_sizes = ((5, 12), (7, 32), (9, 48), (13, 94), (17, 156), (23, 278), (31, 498), (41, 864), (55, 1542), (73, 2704))

chart_errors = map((4, 6, 8, 10, 14, 18, 24, 32, 40, 52, 64)) do n
    Q = sphere_quadrature(sphere, n)
    return (length(Q.points), abs.(map(f -> integrate(sphere, f, Q), functions) .- exact))
end

# Set SPHERICAL_DESIGN_DIR to an existing directory of downloaded files to reuse them.
design_errors = mktempdir() do directory
    data = get(ENV, "SPHERICAL_DESIGN_DIR", directory)
    map(design_sizes) do (t, N)
        Q = ManifoldQuadrature(spherical_design(t, N, data), fill(4π / N, N))
        return (N, abs.(map(f -> integrate(sphere, f, Q), functions) .- exact))
    end
end

rng = MersenneTwister(6439)
mc_errors = map(design_sizes) do (_, N)
    rms = map(functions, exact) do f, value
        estimates = [simple_mc_integrate(sphere, (_, p) -> f(p); N, rng) for _ in 1:64]
        return sqrt(mean(abs2, estimates .- value))
    end
    return (N, rms)
end

gek_errors = map((16, 32, 64, 128, 256, 512)) do n
    samples = map(patch -> chart_samples(sphere, StereographicAtlas(), patch, n), sphere_patches)
    errors = map(functions, euclidean_gradients, exact) do f, euclidean_gradient, value
        surrogates = map(sphere_patches, samples) do patch, a
            return chart_gek(sphere, StereographicAtlas(), patch, a, f, euclidean_gradient)
        end
        surrogate = blend_surrogates(sphere, StereographicAtlas(), sphere_patches, surrogates)
        return abs(integrate(sphere, surrogate, fine_rule) - value)
    end
    return (sum(length, samples), errors)
end
```

    ((32, (0.3157965760497661, 0.24712979286612402)), (44, (0.1404853812724749, 0.09800908035683342)), (100, (0.02250084724576573, 0.010052532549579496)), (200, (1.185658281055435e-5, 0.006575352113133093)), (408, (9.062281113303428e-7, 0.0005764125899645478)), (816, (7.747573819161246e-7, 0.0002444183977594605)))

``` julia
figure = Makie.Figure(size = (850, 330))
for (i, title) in enumerate(("Smooth peak", "Point cusp"))
    ax = Makie.Axis(
        figure[1, i]; title, xlabel = "Integrand evaluations", ylabel = "Error in integral",
        xscale = log10, yscale = log10
    )
    for (label, series) in zip(
            ("Partition of unity", "Spherical t-design", "Monte Carlo RMS", "GEK surrogate"),
            (chart_errors, design_errors, mc_errors, gek_errors)
        )
        Makie.scatterlines!(ax, collect(first.(series)), [max(e[i], eps(exact[i])) for (_, e) in series]; label)
    end
    i == 1 && Makie.axislegend(ax; position = :lb)
end
figure
```

![](integration_files/figure-commonmark/cell-9-output-1.png)

At about 2,700 evaluations, the partition-of-unity rule gives errors of $2.7\times10^{-6}$ for the smooth peak and $2.6\times10^{-5}$ for the cusp. The spherical design reaches floating-point roundoff on the peak and $7.9\times10^{-6}$ on the cusp. The Monte Carlo RMS errors are about $0.037$ and $0.078$, respectively. With 408 evaluations of values and gradients, the GEK surrogate gives errors of $9.1\times10^{-7}$ for the peak and $5.8\times10^{-4}$ for the cusp. The partition-of-unity rule has larger errors up to 2,776 evaluations on the peak and up to 360 evaluations on the cusp. Below 200 evaluations, the fitted surrogates do not yet resolve the integrands, and the GEK errors stay above $10^{-3}$. The regularization of the GEK covariance matrix limits its accuracy: doubling the number of points does not reduce the error for the peak much below $10^{-6}$. Fitting the surrogates takes most of the computing time in this comparison.

The chart error depends on the regularity of the localized pullbacks $f\circ\varphi_i^{-1}\,\chi_i\circ\varphi_i^{-1}\sqrt{\det g_i}$. For a fixed finite cover and a composite Euclidean rule with error $O(h^r)$ on each such pullback, $N\asymp h^{-d}$ gives $O(N^{-r/d})$. Smooth cutoffs preserve the regularity of smooth integrands on chart boundaries. A cusp in the original function persists in any patch whose bump is positive at the cusp. The spherical design’s polynomial exactness applies to ambient polynomials restricted to the sphere. The Gauss–Legendre rule’s polynomial exactness applies to the localized pullbacks, including their bump and metric factors.

### Chart constructions on other compact manifolds

**Embedded torus.** `DefaultTorusAtlas` has angle offsets $(\theta_0,\phi_0)$. Take each offset from $\{0,-\pi\}$, let $L=3\pi/4$, and use $[-L,L]^2$ around every offset. On each circle at least one of the offsets is within $\pi/2$, so the four products of the two one-dimensional bumps cover the torus. For each chart use $\eta(\cos(\theta-\theta_0)-\cos L)\eta(\cos(\phi-\phi_0)-\cos L)$. The cosine makes these functions well-defined across the angular seam. The volume density in the local coordinates is $r(R+r\cos(\theta))$, where $\theta$ is the angle after adding the chart offset.

``` julia
torus = Manifolds.EmbeddedTorus(3.0, 1.0)
torus_atlas = Manifolds.DefaultTorusAtlas()
L = 3π / 4
torus_patches = map(Iterators.product((0.0, -Float64(π)), (0.0, -Float64(π)))) do index
    bump = p -> prod(a -> smooth_cutoff(cos(a) - cos(L)), get_parameters(torus, torus_atlas, index, p))
    return gauss_box_patch(index, L, 2, 64, bump)
end
torus_rule = partition_of_unity_quadrature(torus, torus_atlas, vec(torus_patches))
integrate(torus, _ -> 1, torus_rule), 4π^2 * torus.R * torus.r
```

    (118.43532800249237, 118.4352528130723)

**Real Grassmannian.** A point of $\operatorname{Gr}(n,k)$ is represented by an orthonormal $n\times k$ matrix $P$. The `GrassmannAtlas` charts are indexed by $k$-element row sets $I$. If $C=\binom{n}{k}$, Cauchy–Binet gives $\sum_I |\det P_I|^2=1$. The bumps $b_I(P)=\eta(C|\det P_I|^2-1/2)$ therefore have positive sum and are invariant under a change of orthonormal frame. In chart $I$, the coordinates are $Z=P_{I^c}P_I^{-1}$. On the bump support each entry of $Z$ is bounded by $\sqrt{2C}$ by Cramer’s rule, since it is a ratio of two minors. This gives a box of dimension $k(n-k)$ for each row chart. The metric in these graph coordinates has density $\det(I+Z^\mathsf{T}Z)^{-n/2}$, obtained by taking the determinant of the metric on coordinate variations $U$ with squared norm $\operatorname{tr}((I+Z^\mathsf{T}Z)^{-1}U^\mathsf{T}(I+ZZ^\mathsf{T})^{-1}U)$.

``` julia
grassmann = Grassmann(3, 1)
row_sets = ([1], [2], [3])
C = length(row_sets)
grassmann_patches = map(row_sets) do rows
    bump = p -> smooth_cutoff(C * abs2(det(p[rows, :])) - 0.5)
    return gauss_box_patch(rows, sqrt(2C), manifold_dimension(grassmann), 96, bump)
end
grassmann_rule = partition_of_unity_quadrature(grassmann, GrassmannAtlas(), grassmann_patches)
integrate(grassmann, _ -> 1, grassmann_rule), 2π  # Gr(3, 1) is the antipodal quotient of the round S².
```

    (6.283123466220468, 6.283185307179586)

For `ProductAtlas` with a product metric, take products of the factor patches and bumps. The normalizing sum factors, as does the volume density, so the product nodes and product weights give the corresponding quadrature. The number of nodes also multiplies, which limits tensor rules in high dimensions.

The same construction works for any compact manifold with chart parametrizations and a local metric.

## Distributions

We will now try to verify that volume density correction correctly changes probability density of an exponential-wrapped normal distribution.
`pdf_tangent_space` (defined in the next code block) represents probability density of a normally distributed random variable $X_T$ in the tangent space $T_p \mathcal{M}$.
Its probability density (with respect to the Lebesgue measure of the tangent space) is $f_{X_T}\colon T_p \mathcal{M} \to ℝ$.

`pdf_manifold` (defined below) refers to the probability density of the distribution $X_M$ from the tangent space $T_p \mathcal{M}$ wrapped using exponential map on the manifold.
The formula for probability density with respect to pushforward measure of the Lebesgue measure in the tangent space reads

``` math
f_{X_M}(q) = \sum_{X \in T_p\mathcal{M}, \exp_p(X)=q} \frac{f_{X_T}(X)}{\theta_p(X)}
```

[`volume_density`](@ref) function calculates the correction $\theta_p(X)$.

``` julia
function pdf_tangent_space(M::AbstractManifold, p)
    return pdf(MvNormal(zeros(manifold_dimension(M)), 0.2 * I), p)
end

function pdf_manifold(M::AbstractManifold, q)
    p = [1.0, 0.0, 0.0]
    X = log(M, p, q)
    Xc = get_coordinates(M, p, X, DefaultOrthonormalBasis())
    vd = abs(volume_density(M, p, X))
    if vd > eps()
        return pdf_tangent_space(M, Xc) / vd
    else
        return 0.0
    end
end

println(simple_mc_integrate(Sphere(2), pdf_manifold; N = 1000000))
```

    0.996414147844958

The function `simple_mc_integrate`, defined in the previous section, is used to verify that the density integrates to 1 over the manifold.

Note that our `pdf_manifold` implements a simplified version of $f_{X_M}$ which assumes that the probability mass of `pdf_tangent_space` outside of (local) injectivity radius at $p$ is negligible.
In such case there is only one non-zero summand in the formula for $f_{X_M}(q)$, namely $X=\log_p(q)$.
Otherwise we would have to consider other vectors $Y\in T_p \mathcal{M}$ such that $\exp_p(Y) = q$ in that sum.

Remarkably, exponential-wrapped distributions possess three important qualities [ChevallierLiLuDunson:2022](@cite):

- Densities of $X_M$ are explicit. There is no normalization constant that needs to be computed like in truncated distributions.
- Sampling from $X_M$ is easy. It suffices to get a sample from $X_T$ and pass it to the exponential map.
- If mean of $X_T$ is 0, then there is a simple correspondence between moments of $X_M$ and $X_T$, for example $p$ is the mean of $X_M$.

## Kernel density estimation

We can also make a Pelletier’s isotropic kernel density estimator. Given points $p_1, p_2, \dots, p_n$ on $d$-dimensional manifold $\mathcal M$
the density at point $q$ is defined as

``` math
f(q) = \frac{1}{n h^d} \sum_{i=1}^n \frac{1}{\theta_q(\log_q(p_i))}K\left( \frac{d(q, p_i)}{h} \right),
```

where $h$ is the bandwidth, a small positive number less than the injectivity radius of $\mathcal M$ and $K\colonℝ\toℝ$ is a kernel function.
Note that Pelletier’s estimator can only use radially-symmetric kernels.
The radially symmetric multivariate Epanechnikov kernel used in the example below is described in [LangreneWarin:2019](@cite).

``` julia
struct PelletierKDE{TM <: AbstractManifold, TPts <: AbstractVector}
    M::TM
    bandwidth::Float64
    pts::TPts
end

(kde::PelletierKDE)(::AbstractManifold, p) = kde(p)
function (kde::PelletierKDE)(p)
    n = length(kde.pts)
    d = manifold_dimension(kde.M)
    sum_kde = 0.0
    function epanechnikov_kernel(x)
        if x < 1
            return gamma(2 + d / 2) * (1 - x^2) / (π^(d / 2))
        else
            return 0.0
        end
    end
    for i in 1:n
        X = log(kde.M, p, kde.pts[i])
        Xn = norm(kde.M, p, X)
        sum_kde += epanechnikov_kernel(Xn / kde.bandwidth) / volume_density(kde.M, p, X)
    end
    sum_kde /= n * kde.bandwidth^d
    return sum_kde
end

M = Sphere(2)
pts = rand(M, 8)
kde = PelletierKDE(M, 0.7, pts)
println(simple_mc_integrate(Sphere(2), kde; N = 1000000))
println(kde(rand(M)))
```

    1.0000671575817797
    0.0

## Technical notes

This section contains a few technical notes that are relevant to the problem of integration on manifolds but can be freely skipped on the first read of the tutorial.

### Conflicting statements about volume of a manifold

[`manifold_volume`](@ref) and [`volume_density`](@ref) are closely related to each other, though very few sources explore this connection, and some even claiming a certain level of arbitrariness in defining `manifold_volume`.
Volume is sometimes considered arbitrary because Riemannian metrics on some spaces like the manifold of rotations are defined with arbitrary constants.
However, once a constant is picked (and it must be picked before any useful computation can be performed), all geometric operations must follow in a consistent way: inner products, exponential and logarithmic maps, volume densities, etc.
`Manifolds.jl` consistently picks such constants and provides a unified framework, though it sometimes results in picking a different constant than what is the most popular in some sub-communities.

### Haar measures

On Lie groups the situation regarding integration is more complicated.
Invariance under left or right group action is a desired property that leads one to consider Haar measures [Tornier:2020](@cite).
It is, however, unclear what are the practical benefits of considering Haar measures over the Lebesgue measure of the underlying manifold, which often turns out to be invariant anyway.

## Literature

``` @bibliography
Pages = ["integration.md"]
Canonical=false
```
