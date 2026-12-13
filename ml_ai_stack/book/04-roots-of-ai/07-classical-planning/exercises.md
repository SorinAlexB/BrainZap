# Exercises: 4.7 Classical planning

Solutions are in [`solutions/planning_solutions.py`](solutions/planning_solutions.py) and are checked by the tests. Try each one before you look.

1. **Easy: validate a plan.** Write `is_valid_plan(init, goal, plan)` that returns True only if every action is applicable in turn and the goal holds at the end. Use it to check the six-step plan from the chapter, and to show that the same plan with its first two steps swapped is invalid.
2. **Easy: regression by hand.** For the goal `{on(a, b), handempty}`, decide which of `stack(a, b)`, `unstack(a, b)` and `pickup(a)` are relevant and consistent, and write the regressed goal for each one that is. Confirm with `regress`.
3. **Medium: a new domain.** A robot with one hand moves between `room1` and `room2` and carries boxes (actions `move`, `grab`, `drop`). Write the three schemas, ground them, and find a shortest plan that brings two boxes from `room1` to `room2`. How long is it, and why not shorter?
4. **Medium: a bad heuristic.** Let `h(state)` be the number of goal facts false in the state. Find a state and goal in the blocks world where this overestimates the true cost, so A* using it is not guaranteed optimal.
5. **Hard: proving impossibility.** The goal `{on(a, b), on(b, a)}` cannot be achieved. Show that `graph_lower_bound` reports this, explain in one paragraph which mutex pair is responsible, and compare with how many states breadth-first search expands before giving up.
