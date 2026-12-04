#!/bin/bash

counter=0
for back_time in 2 4 6 8 10 12; do
    for param_set in "ts,pre_optlux" "on_time,off_time"; do
        counter=$((counter+1))
        session_name="exp_${counter}"
        
        tmux new-session -d -s "$session_name" \
            "cd /home/ubuntu/Documents/hcrsimpy-main && \
             BACK_TIME=$back_time PARAM_SET='$param_set' python run_back_time_grid.py"
        echo "Created: $session_name (back_time=$back_time, param_set=$param_set)"
    done
done

tmux list-sessions
