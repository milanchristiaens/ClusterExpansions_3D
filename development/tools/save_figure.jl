# Saving figures: every plot script saves through save_figure(plt, path). By default we write a PDF (vector graphics, sharp at any zoom); CE_PLOT_FORMAT = png or both
# adds a PNG at CE_PLOT_DPI (default 300). The extension of path is replaced by the chosen format. Next to this screen version we save a thesis version in the subfolder
# thesis/: the width of the thesis text, print font sizes, no titles. A figure made with panel_figure gets one thesis file per panel (_a, _b, ...).

if !@isdefined(PLOT_FORMAT)
    const PLOT_FORMAT = lowercase(get(ENV, "CE_PLOT_FORMAT", "pdf"))   # pdf, png or both
    const PLOT_DPI = parse(Int, get(ENV, "CE_PLOT_DPI", "300"))        # only for PNG; the sizes of the figures stay in pixels at 100 dpi
    PLOT_FORMAT in ("pdf", "png", "both") || error("CE_PLOT_FORMAT = $PLOT_FORMAT: use pdf, png or both")

    # thesis version: text width of the thesis (preamble.tex), width of one panel (half: two panels side by side in LaTeX, full: one panel over the whole width)
    const THESIS_TEXT_WIDTH_CM = 14.6
    const THESIS_PANEL_WIDTH = lowercase(get(ENV, "CE_THESIS_PANEL_WIDTH", "half"))
    THESIS_PANEL_WIDTH in ("half", "full") || error("CE_THESIS_PANEL_WIDTH = $THESIS_PANEL_WIDTH: use half or full")
    const THESIS_ASPECT = Dict("full" => 0.62, "half" => 0.85)      # height / width
    const THESIS_FONTS = Dict("full" => (; guidefontsize = 9, tickfontsize = 8, legendfontsize = 7),
                              "half" => (; guidefontsize = 7, tickfontsize = 6, legendfontsize = 5))
    const THESIS_LINE_SCALE = 0.7     # line widths of the thesis version, relative to the screen version
    const THESIS_MARKER_SCALE = 0.6   # marker sizes of the thesis version, relative to the screen version
    # the panels of a figure made with panel_figure, kept for the thesis version (filled by panel_figure, emptied by save_figure)
    const THESIS_PANELS = IdDict{Any, Vector{Any}}()

    # One screen figure of the panels next to each other (a panel that is nothing is left out); the thesis version saves every panel on its own.
    function panel_figure(panels; kwargs...)
        ps = filter(!isnothing, panels)
        copies = [deepcopy(p) for p in ps]
        plt = plot(ps...; kwargs...)
        length(copies) > 1 && (THESIS_PANELS[plt] = copies)
        return plt
    end

    function write_formats(plt, base, files)
        if PLOT_FORMAT in ("pdf", "both")
            savefig(plt, base * ".pdf")
            push!(files, base * ".pdf")
        end
        if PLOT_FORMAT in ("png", "both")
            plot!(plt; dpi = PLOT_DPI)
            savefig(plt, base * ".png")
            push!(files, base * ".png")
        end
        return files
    end

    # a copy of q for the thesis: the whole text width (kind = full) or about half of it (half), sizes in pixels at 100 dpi; no titles, print fonts,
    # and the legend labels passed through thesis_label
    function thesis_copy(q, kind, thesis_label)
        w = round(Int, (kind == "full" ? 1.0 : 0.49) * THESIS_TEXT_WIDTH_CM / 2.54 * 100)
        t = deepcopy(q)
        plot!(t; size = (w, round(Int, THESIS_ASPECT[kind] * w)), plot_title = "", title = "", margin = 1Plots.mm, left_margin = 2Plots.mm,
              bottom_margin = 2Plots.mm, THESIS_FONTS[kind]...)
        for sp in t.subplots, s in sp.series_list
            s[:label] isa AbstractString && (s[:label] = thesis_label(s[:label]))
            s[:linewidth] isa Real && (s[:linewidth] *= THESIS_LINE_SCALE)
            s[:markersize] isa Real && (s[:markersize] *= THESIS_MARKER_SCALE)
            s[:markerstrokewidth] isa Real && (s[:markerstrokewidth] *= THESIS_LINE_SCALE)
        end
        return t
    end

    # returns the path of the first file written; thesis_label shortens the legend labels of the thesis version
    function save_figure(plt, path; thesis_label = identity)
        base = splitext(path)[1]
        files = write_formats(plt, base, String[])
        panels = pop!(THESIS_PANELS, plt, nothing)
        try
            tbase = joinpath(dirname(base), "thesis", basename(base))
            mkpath(dirname(tbase))
            if panels === nothing
                write_formats(thesis_copy(plt, "full", thesis_label), tbase, String[])
            else
                for (i, p) in enumerate(panels)
                    write_formats(thesis_copy(p, THESIS_PANEL_WIDTH, thesis_label), tbase * "_" * ('a' + i - 1), String[])
                end
            end
        catch err
            @warn "thesis version of $(basename(base)) not made" exception = (err, catch_backtrace())
        end
        return first(files)
    end
end
