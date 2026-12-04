# Saving figures: every plot script saves through save_figure(plt, path). By default we write both a PDF (vector graphics, sharp at any zoom) and a PNG
# at CE_PLOT_DPI (default 300); CE_PLOT_FORMAT = pdf or png gives only one. The extension of path is replaced by the chosen format.

if !@isdefined(PLOT_FORMAT)
    const PLOT_FORMAT = lowercase(get(ENV, "CE_PLOT_FORMAT", "both"))   # pdf, png or both
    const PLOT_DPI = parse(Int, get(ENV, "CE_PLOT_DPI", "300"))        # only for PNG; the sizes of the figures stay in pixels at 100 dpi
    PLOT_FORMAT in ("pdf", "png", "both") || error("CE_PLOT_FORMAT = $PLOT_FORMAT: use pdf, png or both")

    # returns the path of the first file written
    function save_figure(plt, path)
        base = splitext(path)[1]
        files = String[]
        if PLOT_FORMAT in ("pdf", "both")
            savefig(plt, base * ".pdf")
            push!(files, base * ".pdf")
        end
        if PLOT_FORMAT in ("png", "both")
            plot!(plt; dpi = PLOT_DPI)
            savefig(plt, base * ".png")
            push!(files, base * ".png")
        end
        return first(files)
    end
end
