import numpy as np
import os


def generate_synthetic_dataset(
    n=2000,
    dim=5,
    num_clusters=100,
    num_groups=10,
    sigma=0.05,
    seed=0,
):
    np.random.seed(seed)
    os.makedirs("syne", exist_ok=True)
    centers = np.random.uniform(low=0.0, high=1.0, size=(num_clusters, dim))
    cluster_id = np.random.randint(0, num_clusters, size=n)
    X = np.zeros((n, dim))

    for i in range(n):
        X[i] = np.random.normal(loc=centers[cluster_id[i]], scale=sigma, size=dim)

    groups = np.random.randint(0, num_groups, size=n)

    coord_file = f"syne_newgroup/new_syn_{num_groups}.csv"
    group_file = f"syne_newgroup/new_syn_groups_{num_groups}.txt"
    np.savetxt(
        coord_file,
        X,
        delimiter=",",
        fmt="%.6f"
    )
    with open(group_file, "w") as f:
        for g in groups:
            f.write(f"{g}\n")

    print("=" * 40)
    print("Synthetic dataset generated successfully.")
    print(f"Number of points : {n}")
    print(f"Dimension        : {dim}")
    print(f"Clusters         : {num_clusters}")
    print(f"Groups           : {num_groups}")
    print(f"Sigma            : {sigma}")
    print(f"Coordinate file  : {coord_file}")
    print(f"Group file       : {group_file}")
    print("=" * 40)


if __name__ == "__main__":
    generate_synthetic_dataset(
        n=10000,
        dim=5,
        num_clusters=10,
        num_groups=7,
        sigma=0.05,
        seed=7
    )
