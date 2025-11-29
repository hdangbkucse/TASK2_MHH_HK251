from collections import deque
import numpy as np
from .PetriNet import PetriNet
from typing import Set, Tuple

def bfs_reachable(pn: PetriNet) -> Set[Tuple[int, ...]]:
    
    # Initialize
    M0_tuple = tuple(map(int, pn.M0))
    visited = {M0_tuple}
    queue = deque([M0_tuple])

    n_places = len(pn.place_ids)
    n_trans = len(pn.trans_ids)

    i_rows, i_cols = pn.I.shape
    o_rows, o_cols = pn.O.shape

    I_transposed = (i_cols == n_places and i_rows != n_places)
    O_transposed = (o_cols == n_places and o_rows != n_places)

    def get_weight(matrix, rows, cols, is_transposed, p, t):
        if is_transposed:
            if t < rows and p < cols:
                return matrix[t][p]
        else:
            if p < rows and t < cols:
                return matrix[p][t]
        return 0
    # -------------------------------------

    while queue:
        M = queue.popleft()
        M_list = list(M)

        for t_idx in range(n_trans):
            enabled = True
            
            for p_idx in range(n_places):
                weight_in = get_weight(pn.I, i_rows, i_cols, I_transposed, p_idx, t_idx)
                if M_list[p_idx] < weight_in:
                    enabled = False
                    break
            
            if not enabled:
                continue

            next_M_list = []
            possible_safety_violation = False

            for p_idx in range(n_places):
                weight_in = get_weight(pn.I, i_rows, i_cols, I_transposed, p_idx, t_idx)
                weight_out = get_weight(pn.O, o_rows, o_cols, O_transposed, p_idx, t_idx)
                
                new_tokens = M_list[p_idx] - weight_in + weight_out
                
                if new_tokens > 1:
                    possible_safety_violation = True
                    break
                next_M_list.append(new_tokens)
            
            if possible_safety_violation:
                continue

            M_prime_tuple = tuple(next_M_list)

            if M_prime_tuple not in visited:
                visited.add(M_prime_tuple)
                queue.append(M_prime_tuple)

    return visited