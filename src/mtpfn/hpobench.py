import numpy as np
import torch

default_device = "cpu"


def drop_columns(df, relevant_columns, num_final_features):
    df = df.copy()
    # fixes one value per column by choosing the value
    # that leads to the most diverse ys
    dropped_columns = []
    dropped_values = []
    for _ in range(len(relevant_columns) - num_final_features):
        # filter
        max_rows = 0
        best_value = None
        best_column = None
        for column in relevant_columns:
            # Iterate through each unique value in the column
            for value in df[column].unique():
                # Filter the DataFrame
                filtered_df = df[df[column] == value]
                num_rows = filtered_df["function_value"].nunique()

                # Check if this value retains the most rows
                if num_rows > max_rows:
                    max_rows = num_rows
                    best_value, best_column = value, column

        df = df[df[best_column] == best_value]
        df = df.drop(best_column, axis=1)

        relevant_columns.remove(best_column)
        dropped_columns.append(best_column)
        dropped_values.append(best_value)

    final_columns = [
        column for column in relevant_columns if column not in dropped_columns
    ]

    return df, final_columns, dropped_columns, dropped_values


def get_torch_format_hpobench(
    target_df,
    source_dfs,
    max_num_features,
    problem,
    device=default_device,
    normalize_x=True,
):
    processed_dfs = []
    for df in [target_df] + source_dfs:
        df = df.copy()
        df["function_value"] = df["result"].apply(lambda x: x["function_value"])
        if problem == "rf":
            relevant_columns = [
                "max_depth",
                "max_features",
                "min_samples_leaf",
                "min_samples_split",
            ]
            df["max_depth"] = np.log(df["max_depth"])
            df["min_samples_split"] = np.log(df["min_samples_split"])
        elif problem == "lr":
            relevant_columns = ["alpha", "eta0"]
            df["alpha"] = np.log(df["alpha"])
            df["eta0"] = np.log(df["eta0"])
        elif problem == "svm":
            relevant_columns = ["C", "gamma"]
            df["C"] = np.log(df["C"])
            df["gamma"] = np.log(df["gamma"])
        elif problem == "xgb":
            relevant_columns = ["colsample_bytree", "eta", "max_depth", "reg_lambda"]
            df["eta"] = np.log(df["eta"])
            df["max_depth"] = np.log(df["max_depth"])
            df["reg_lambda"] = np.log(df["reg_lambda"])
        elif problem == "nn":
            relevant_columns = [
                "alpha",
                "batch_size",
                "depth",
                "learning_rate_init",
                "width",
            ]
            df["alpha"] = np.log(df["alpha"])
            df["batch_size"] = np.log(df["batch_size"])
            df["learning_rate_init"] = np.log(df["learning_rate_init"])
            df["width"] = np.log(df["width"])

        df = df.groupby(relevant_columns, as_index=False).mean(numeric_only=True)
        processed_dfs.append(df)

    # eventually remove when we train on more features
    # drops columns to get maximum output diversity in target task
    target_df = processed_dfs[0]
    target_df, final_columns, dropped_columns, dropped_values = drop_columns(
        target_df, relevant_columns, max_num_features
    )

    result_xs = []
    result_ys = []
    for df in processed_dfs:
        # limit to non-dropped columns
        for column, value in zip(dropped_columns, dropped_values):
            df = df[df[column] == value]

        # normalize to [0, 1]
        xs = torch.tensor(df[final_columns].values).double()
        if normalize_x:
            xs = xs - xs.min(0, keepdim=True)[0]
            max_values = xs.max(dim=0, keepdim=True)[0].clamp_min(1e-12)
            xs = xs / max_values

        # NEGATE VALID_LOSS
        ys = -torch.tensor(df["function_value"].values).unsqueeze(-1)

        result_xs.append(xs.float().to(device))
        result_ys.append(ys.float().to(device))

    return result_xs[0], result_ys[0], result_xs[1:], result_ys[1:]
