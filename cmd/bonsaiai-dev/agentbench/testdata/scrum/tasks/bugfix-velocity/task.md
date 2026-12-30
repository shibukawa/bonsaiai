# Velocity is too low for a new team

Our team has closed only two sprints so far. We finished 8 points in the first and 5 in the
second, so I expect a velocity of 6.5. The product's velocity
(`GET /api/products/{id}/velocity`, the number shown on the page) says 4.33.

With `?sprints=2` it says 6.5, as expected. With `?sprints=5` it drops to 2.6. After a third
sprint closed it looked right again.

Expected: the velocity is the mean over the closed sprints there are, when there are fewer than
asked for: 6.5 with two closed sprints of 8 and 5, whatever the window. The list of sprints in
the answer is already right (the two sprints); only the number is wrong.
