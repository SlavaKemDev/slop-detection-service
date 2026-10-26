#!/usr/bin/env bash
set -euo pipefail
umask 077

repo=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
state_dir="$HOME/.local/state/non-slop"
marker="$state_dir/deployed-commit"

compose() {
    sudo -n docker compose --project-name non-slop \
        --file compose.yaml --file compose.production.yaml --profile telegram "$@"
}

deploy_revision() {
    python3 -m services.inference.prepare_model \
        services/inference/artifacts/roi_soup_r480x_fill_source.zip \
        services/inference/models/A.pth services/inference/models/B.pth \
        --classifier services/inference/models/edit_source/best.joblib &&
        compose build &&
        compose up --detach --wait --wait-timeout 240
}

main() {
    mkdir -p "$state_dir"
    exec 9>"$state_dir/deploy.lock"
    flock -n 9 || return 0
    # Git checkouts and generated sources must be readable by container user 10001.
    umask 022
    cd "$repo"

    if [[ $(git branch --show-current) != main ]]; then
        echo "Deployment requires the main branch." >&2
        return 1
    fi
    if ! git diff --quiet || ! git diff --cached --quiet; then
        echo "Tracked files have local changes; refusing deployment." >&2
        return 1
    fi
    git fetch --no-tags origin main
    local target deployed="" status
    target=$(git rev-parse refs/remotes/origin/main)
    if [[ -f "$marker" ]]; then
        deployed=$(cat "$marker")
        if [[ ! "$deployed" =~ ^[0-9a-f]{40}$ ]]; then
            echo "Invalid deployed commit marker." >&2
            return 1
        fi
    fi
    if [[ "$target" == "$deployed" && $(git rev-parse HEAD) == "$target" ]]; then
        return 0
    fi
    git merge-base --is-ancestor HEAD "$target" || {
        echo "main cannot fast-forward to origin/main; refusing deployment." >&2
        return 1
    }
    git merge --ff-only "$target"
    if deploy_revision; then
        printf '%s\n' "$target" >"$marker.tmp"
        mv "$marker.tmp" "$marker"
        echo "Deployed $target."
        return 0
    else
        status=$?
    fi

    if [[ -n "$deployed" && "$deployed" != "$target" ]] && git cat-file -e "$deployed^{commit}"; then
        echo "Deployment failed; restoring $deployed." >&2
        trap 'git -C "$repo" switch main' EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
        git switch --detach "$deployed"
        if ! deploy_revision; then
            echo "Rollback failed; inspect non-slop containers and deployment logs." >&2
        fi
        git switch main
        trap - EXIT INT TERM
    fi
    return "$status"
}

main "$@"
