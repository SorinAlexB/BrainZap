# Exercises: 6.14 Clustering

Solutions are in [`solutions/clustering_solutions.py`](solutions/clustering_solutions.py) and are checked by [`tests/test_clustering.py`](tests/test_clustering.py).

1. **Easy: silhouette by hand.** Four points on a line, 0, 1, 4, 5, are clustered as {0, 1} and {4, 5}. Compute s(i) for each point and the silhouette score. Then move point 1 into the other cluster and recompute its s. What does the sign tell you?
2. **Easy: watch the objective.** Write `lloyd_history(X, init_centers)` that returns the inertia after every assignment step and every update step. Check on several random initializations that the list never increases, and explain from the two steps why it cannot.
3. **Medium: choosing ε for DBSCAN.** Write `k_distance(X, k)` that returns every point's distance to its k-th nearest neighbour (counting the point itself as the first, as DBSCAN's `min_samples` does), sorted. Compare with `sklearn.neighbors.NearestNeighbors`. Plot it for the moons data of Step 5 with k = 5 and read off an ε near the bend. Does it agree with the ε = 0.2 used in the chapter?
4. **Medium: are the clusters real?** Write `kmeans_stability(X, k, n_boot, seed)`: fit k-means on the full data and on bootstrap resamples, assign all points to the nearest bootstrap center, and return the mean ARI with the full-data labels. Show that on three well-separated blobs k = 3 is more stable than k = 7.
5. **Hard: cut a dendrogram.** Write `cut_tree(merges, n, height)` that turns the merge list returned by `agglomerative` into flat cluster labels by applying every merge at or below `height`. Check it against `scipy.cluster.hierarchy.fcluster(Z, height, criterion="distance")`. (Hint: a union-find structure over the 2n − 1 node ids.)
