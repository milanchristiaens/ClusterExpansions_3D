# How many cores a job needs for its memory (1.86 GiB per core), for the submit scripts of this folder.

# vbpeps_cores chienv_chipeps D_CE: at least 3. The memory grows with the square of the enlarged corner, χenv χpeps² D_CE
vbpeps_cores() {
    awk -v s="$1" -v D="$2" 'BEGIN { split(s, x, "_"); n = x[1] * x[2]^2 * D; gib = 3.6 + 0.038 * 8 * n^2 / 1e6; c = 1.25 * gib / 1.86; c = (c > int(c)) ? int(c) + 1 : int(c); print (c < 3) ? 3 : c }'
}
# pepo_cores D [betas]: of the evolution at D, with 4 β at the same time, or fewer
pepo_cores() {
    if [ "$1" -ge 16 ] && [ "${2:-4}" -le 2 ]; then echo 12; elif [ "$1" -ge 16 ]; then echo 20; elif [ "${2:-4}" -le 2 ]; then echo 4; elif [ "$1" -ge 10 ] && [ "${2:-4}" -ge 4 ]; then echo 8; else echo 6; fi
}
