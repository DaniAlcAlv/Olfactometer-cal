import pandas as pd
import matplotlib.pyplot as plt
from utils.plots import draw_groups_of_pulses

verbose = True

# -----------------------------
# Saving data to csv and png
# -----------------------------
def save_pulses(groups_of_pulses: dict, path: str) -> pd.DataFrame:
    rows = []

    for group in groups_of_pulses.values():
        # Base metadata
        all_info_dict = {
            "rig": group.rig,
            "computer": group.computer,
            "channel": group.channel,
            "odorant": group.odorant,
            "flow": group.flow,
            "dilution": group.dilution,
            "envalve": group.pulses_created_by_envalve,
        }

        # Add metrics
        for metric, summary in group.metrics.items():
            all_info_dict[metric] = summary["mean"]
            all_info_dict[f"{metric}_std"] = summary["std"]

        rows.append(all_info_dict)

    df = pd.DataFrame(rows)
    df.to_csv(f"{path}/summary.csv", index=False)

    fig = draw_groups_of_pulses(groups_of_pulses, save_path=f"{path}/pulses.png", show=False)
    plt.close(fig)

    return df
