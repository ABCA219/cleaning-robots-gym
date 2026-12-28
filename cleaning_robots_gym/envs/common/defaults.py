"""Default parameters for the journal CleaningRobots-v0 benchmark."""

ACTION_LABELS = {
    "N": "North",
    "S": "South",
    "E": "East",
    "W": "West",
    "Clean": "Clean",
    "Charge": "Charge",
    "Stay": "Stay",
}
ACTIONS = tuple(ACTION_LABELS)

# The original feature order is part of the checkpoint format.
LOCAL_OFFSETS = ((0, 0), (-1, 0), (0, 1), (1, 0), (0, -1),
                 (-1, -1), (-1, 1), (1, 1), (1, -1))
