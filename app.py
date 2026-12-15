
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
import folium
from streamlit_folium import st_folium


st.set_page_config(
    page_title="Päivän liikunta",
    page_icon="🏃",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

ACCELEROMETER_FILE = BASE_DIR / "Accelerometer.csv"
LOCATION_FILE = BASE_DIR / "Location.csv"


@st.cache_data
def load_data():
    acceleration = pd.read_csv(ACCELEROMETER_FILE)
    location = pd.read_csv(LOCATION_FILE, encoding="utf-8-sig")

    location.columns = [
        column.replace("Â", "") for column in location.columns
    ]

    return acceleration, location


def calculate_steps(data, sampling_rate):
    data = np.asarray(data, dtype=float)
    data = np.nan_to_num(data)

    filtered = signal.butter(
        3,
        [0.7, 3.0],
        btype="bandpass",
        fs=sampling_rate,
        output="sos"
    )

    filtered_data = signal.sosfiltfilt(filtered, data)

    peaks, _ = signal.find_peaks(
        filtered_data,
        distance=int(sampling_rate * 0.3),
        prominence=max(np.std(filtered_data) * 0.5, 0.01)
    )

    return filtered_data, len(peaks)


def calculate_distance(latitudes, longitudes):
    lat1 = np.radians(latitudes[:-1])
    lat2 = np.radians(latitudes[1:])
    lon1 = np.radians(longitudes[:-1])
    lon2 = np.radians(longitudes[1:])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return 6371000 * 2 * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )


def filter_gps_route(location):
    gps = location.copy()

    required_columns = [
        "Time (s)",
        "Latitude (°)",
        "Longitude (°)",
        "Horizontal Accuracy (m)"
    ]

    gps = gps.dropna(subset=required_columns)

    for column in required_columns:
        gps[column] = pd.to_numeric(
            gps[column],
            errors="coerce"
        )

    gps = gps.dropna(subset=required_columns)

    gps = gps[
        (gps["Horizontal Accuracy (m)"] <= 20)
        & gps["Latitude (°)"].between(-90, 90)
        & gps["Longitude (°)"].between(-180, 180)
    ]

    gps = gps.sort_values("Time (s)").reset_index(drop=True)

    if len(gps) < 2:
        return gps

    route_indices = [0]

    for index in range(1, len(gps)):
        previous = route_indices[-1]

        distance = calculate_distance(
            gps.loc[[previous, index], "Latitude (°)"].to_numpy(),
            gps.loc[[previous, index], "Longitude (°)"].to_numpy()
        )[0]

        time_difference = (
            gps.loc[index, "Time (s)"]
            - gps.loc[previous, "Time (s)"]
        )

        if time_difference <= 0:
            continue

        speed = distance / time_difference

        if distance <= 30 and speed <= 5:
            route_indices.append(index)

    return gps.iloc[route_indices].reset_index(drop=True)


def main():
    st.title("🏃 Päivän liikunta")
    st.write("Phyphox-mittauksen analysointi")

    if (
        not ACCELEROMETER_FILE.exists()
        or not LOCATION_FILE.exists()
    ):
        st.error(
            "Mittauksen CSV-tiedostoja ei löytynyt projektikansiosta."
        )
        return

    acceleration, location = load_data()

    time = acceleration["Time (s)"].to_numpy(dtype=float)

    if len(time) < 10:
        st.error("Kiihtyvyysmittauksessa ei ole riittävästi dataa.")
        return

    sampling_rate = 1 / np.median(np.diff(time))

    if not 6 <= sampling_rate <= 1000:
        st.error("Kiihtyvyysmittauksen näytteenottotaajuus on virheellinen.")
        return

    duration = time[-1] - time[0]

    components = {
        "X": "Linear Acceleration x (m/s^2)",
        "Y": "Linear Acceleration y (m/s^2)",
        "Z": "Linear Acceleration z (m/s^2)"
    }

    results = {}

    for name, column in components.items():
        filtered, steps = calculate_steps(
            acceleration[column].to_numpy(),
            sampling_rate
        )

        results[name] = (filtered, steps)

    selected_axis = max(
        results,
        key=lambda axis: np.std(results[axis][0])
    )

    filtered_data, step_count = results[selected_axis]

    frequencies, power = signal.periodogram(
        filtered_data,
        fs=sampling_rate
    )

    walking_band = (
        (frequencies >= 0.7)
        & (frequencies <= 3.0)
    )

    if np.any(walking_band):
        walking_frequencies = frequencies[walking_band]
        walking_power = power[walking_band]

        main_peak = np.argmax(walking_power)

        frequency = walking_frequencies[main_peak]
        fourier_steps = round(frequency * duration)
    else:
        frequency = 0
        fourier_steps = 0

    valid_gps = filter_gps_route(location)

    distance = 0.0
    average_speed = 0.0

    if len(valid_gps) >= 2:
        latitudes = valid_gps["Latitude (°)"].to_numpy()
        longitudes = valid_gps["Longitude (°)"].to_numpy()
        gps_time = valid_gps["Time (s)"].to_numpy()

        distances = calculate_distance(
            latitudes,
            longitudes
        )

        distance = np.sum(distances)

        gps_duration = gps_time[-1] - gps_time[0]

        if gps_duration > 0:
            average_speed = distance / gps_duration

    average_step_length = (
        distance / step_count
        if step_count > 0
        else 0
    )

    st.subheader("Mittauksen tulokset")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Askeleet", step_count)
    col2.metric("Fourier-askeleet", fourier_steps)
    col3.metric("Keskinopeus", f"{average_speed:.2f} m/s")
    col4.metric("Matka", f"{distance:.1f} m")
    col5.metric("Askelpituus", f"{average_step_length:.2f} m")

    st.caption(
        f"Analysoitu kiihtyvyyden {selected_axis}-komponentti. "
        f"Mittauksen kesto {duration:.1f} sekuntia."
    )

    st.subheader("Suodatettu kiihtyvyys")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(time, filtered_data)
    ax.set_xlabel("Aika (s)")
    ax.set_ylabel("Kiihtyvyys (m/s²)")
    ax.grid()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Tehospektri")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(frequencies, power)
    ax.set_xlabel("Taajuus (Hz)")
    ax.set_ylabel("Teho")
    ax.set_xlim(0, 5)
    ax.grid()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("GPS-reitti")

    if len(valid_gps) >= 2:
        latitudes = valid_gps["Latitude (°)"].to_numpy()
        longitudes = valid_gps["Longitude (°)"].to_numpy()

        center = [
            np.mean(latitudes),
            np.mean(longitudes)
        ]

        route_map = folium.Map(
            location=center,
            zoom_start=16
        )

        folium.PolyLine(
            list(zip(latitudes, longitudes)),
            color="blue",
            weight=4
        ).add_to(route_map)

        folium.Marker(
            [latitudes[0], longitudes[0]],
            tooltip="Aloitus"
        ).add_to(route_map)

        folium.Marker(
            [latitudes[-1], longitudes[-1]],
            tooltip="Lopetus"
        ).add_to(route_map)

        st_folium(
            route_map,
            width=1000,
            height=500
        )
    else:
        st.warning(
            "GPS-pisteitä ei ole riittävästi reittikarttaan."
        )


if __name__ == "__main__":
    main() 
