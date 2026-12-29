// pick_two: the token of the rank with the larger logit, the first rank's of equal ones. `both` has a row of pick_row's a rank.
if (thread_position_in_grid.x == 0) out[0] = int(both[0] < both[4] ? both[5] : both[1]);
