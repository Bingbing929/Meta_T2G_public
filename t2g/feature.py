"""Feature engineering (Section III-B of the paper).

Input: binary signal states (1 = green) and binary detector states, one row per second.
Output per sample and signal: a (P, 8) matrix whose rows combine
  - aggregated features of the previous h cycles: red time, green time, flow in red, flow in green, occupancy
  - instantaneous features of the last p seconds: signal state, detector state, time-to-red (T2R)
and the label T2G (remaining red time, 0 during green).
"""
import numpy as np
import pandas as pd

RED, GREEN = 0, 1


def cycle_feature(sg_data, ld_data, mapping):
    """Per signal: one row per cycle (red onset -> end of the following green)."""
    signals = sg_data.columns[1:]
    cycle_features = {}
    for signal in signals:
        detector = mapping[signal]
        data = sg_data[signal].reset_index(drop=True)
        cycles = []
        in_cycle = False
        for i in range(len(data)):
            current_state = data[i]
            if current_state == RED and not in_cycle:
                cycle_start_index = i
                in_cycle = True
            elif current_state == GREEN and in_cycle:
                if i == len(data) - 1 or data[i + 1] == RED:
                    cycle_end_index = i
                    cycle_length = cycle_end_index - cycle_start_index + 1
                    red_time = (data[cycle_start_index:cycle_end_index + 1] == RED).sum()
                    green_time = cycle_length - red_time
                    cycles.append((len(cycles), cycle_length, red_time, green_time, cycle_start_index, cycle_end_index))
                    in_cycle = False

        cycle_df = pd.DataFrame(cycles, columns=['Cycle_Number', 'Cycle_Length', 'Red_Time', 'Green_Time',
                                                 'Cycle_Start_Index', 'Cycle_End_Index'])
        for index, row in cycle_df.iterrows():
            start_index, end_index = row['Cycle_Start_Index'], row['Cycle_End_Index']
            cycle_signal_data = sg_data[signal][start_index:end_index + 1].reset_index(drop=True)
            cycle_detector_data = ld_data[detector][start_index:end_index + 1].reset_index(drop=True)
            if len(cycle_signal_data) > 1:
                cycle_signal_data = cycle_signal_data[1:]
                cycle_detector_data = cycle_detector_data[1:]
            # a vehicle leaving the detection zone = detector state 1 -> 0
            detector_changes = (cycle_detector_data.shift(1) > 0) & (cycle_detector_data == 0)
            flow_red = cycle_detector_data[detector_changes & (cycle_signal_data == RED)].count()
            flow_green = cycle_detector_data[detector_changes & (cycle_signal_data == GREEN)].count()
            total_time = row['Red_Time'] + row['Green_Time']
            occupancy = cycle_detector_data.sum() / total_time if total_time else 0
            cycle_df.loc[index, 'Flow_Red'] = flow_red
            cycle_df.loc[index, 'Flow_Green'] = flow_green
            cycle_df.loc[index, 'Occupancy'] = occupancy

        cycle_df.columns = [f'{col}_{signal}' if col != 'Cycle_Number' else col for col in cycle_df.columns]
        cycle_features[signal] = cycle_df
    return cycle_features


def compute_T2R(column):
    """Elapsed red time (0 during green, NaN before the first green)."""
    result = []
    last_green = None
    for idx, val in enumerate(column):
        if val == 1:
            last_green = idx
            result.append(0)
        else:
            result.append(idx - last_green if last_green is not None else np.nan)
    return result


def compute_T2G(column):
    """Remaining red time until the next green (0 during green and after the last green)."""
    result = []
    for idx, val in enumerate(column):
        if val == 1:
            result.append(0)
        else:
            next_green = next((i for i, v in enumerate(column[idx:]) if v == 1), None)
            result.append(next_green if next_green else 0)
    return result


def time_feature(sg_data, ld_data, mapping):
    signals = sg_data.columns[1:]
    time_features = {}
    for signal in signals:
        detector = mapping[signal]
        time_features[signal] = pd.DataFrame({
            'Common_Timestamp': sg_data[signal].index,
            signal: sg_data[signal],
            detector: ld_data[detector],
            f'T2R-{signal}': compute_T2R(sg_data[signal]),
            f'T2G-{signal}': compute_T2G(sg_data[signal]),
        })
    return time_features


def find_cycle_for_timestamp(label_timestamp, cycle_data, signal):
    start_col, end_col = f'Cycle_Start_Index_{signal}', f'Cycle_End_Index_{signal}'
    for _, cycle in cycle_data.iterrows():
        if cycle[start_col] <= label_timestamp <= cycle[end_col]:
            return cycle['Cycle_Number']
    return None


def find_full_cycle_window(cycle_data, cycle_number, h):
    """h consecutive completed cycles preceding the current one (None if not available)."""
    cycle_number = int(cycle_number)
    for potential_start in range(cycle_number, cycle_number - h, -1):
        potential_end = potential_start - h + 1
        cycle_window = cycle_data.loc[cycle_data['Cycle_Number'].between(potential_end - 1, potential_start - 1)]
        if len(cycle_window) == h:
            return cycle_window
    return None


def create_aligned_windows(time_data, cycle_data, signal, mapping, p, h):
    detector = mapping[signal]
    selected_columns_cycle = [f'Red_Time_{signal}', f'Green_Time_{signal}', f'Flow_Red_{signal}',
                              f'Flow_Green_{signal}', f'Occupancy_{signal}']
    selected_columns_time = [signal, detector, f'T2R-{signal}']
    X, Y, timestamps = [], [], []
    for i in range(len(time_data) - p + 1):
        label_timestamp = time_data['Common_Timestamp'].iloc[i]
        cycle_number = find_cycle_for_timestamp(label_timestamp, cycle_data, signal)
        if cycle_number is None:
            continue
        cycle_window = find_full_cycle_window(cycle_data, cycle_number, h)
        if cycle_window is None:
            continue
        time_features = time_data.loc[label_timestamp - p + 1:label_timestamp][selected_columns_time].values
        cycle_features = cycle_window[selected_columns_cycle].values
        if not np.isnan(time_features).any() and not np.isnan(cycle_features).any():
            X.append(np.concatenate((cycle_features, time_features), axis=1))
            Y.append(time_data.loc[label_timestamp, f'T2G-{signal}'])
            timestamps.append(label_timestamp)
    return np.array(X), np.array(Y), np.array(timestamps)


def combination(cycle_feature, time_feature, signals, mapping, p, h):
    """Stack all signals of an intersection, keeping only timestamps valid for every signal.
    Returns X (T, Q, P, 8) and Y (T, Q)."""
    xs, ys, ts = [], [], []
    for signal in signals:
        X, Y, timestamps = create_aligned_windows(time_feature[signal], cycle_feature[signal], signal, mapping, p, h)
        if len(timestamps) > 0:
            xs.append(X)
            ys.append(Y)
            ts.append(timestamps)
    common = set(ts[0])
    for t in ts[1:]:
        common.intersection_update(t)
    final_x, final_y = [], []
    for X, Y, timestamps in zip(xs, ys, ts):
        idx = [i for i, t in enumerate(timestamps) if t in common]
        final_x.append(X[idx])
        final_y.append(Y[idx])
    return np.stack(final_x, axis=1), np.stack(final_y, axis=1)
