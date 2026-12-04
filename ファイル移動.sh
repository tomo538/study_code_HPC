for dir in hcrsimpy-main/datasets/back*.0h_*; do
    name=$(basename "$dir")

    h=$(echo "$name" | sed -E 's/^back([0-9]+)\.0h_.*/\1/')
    taux=$(echo "$name" | sed -E 's/.*_tau(.*)$/\1/')
    person=$(echo "$taux" | awk -F'_' '{print NF}')

    dest="hcrsimpy-main/datasets/BACK_${h}h/${person}person/taux_${taux}"

    mkdir -p "$dest"
    mv "$dir/bayes_opt_log.json" "$dest/bayes_opt_log.json"
done