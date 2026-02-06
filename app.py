import streamlit as st
import pandas as pd
import pydeck as pdk
import dill  # Use dill instead of pickle for better function serialization
import numpy as np
from datetime import datetime

# Set page configuration
st.set_page_config(layout="wide", page_title="Bus Disruption Risk Map & Severity Predictor")

# Navigation
page = st.sidebar.radio("Navigate", ["Risk Analysis Map", "Disruption Severity Predictor"])

# --- PAGE 1: RISK MAP ---
if page == "Risk Analysis Map":
    st.title("UK Bus Disruption Risk 3D Map")
    st.markdown("Visualizing vulnerability zones based on historical disruption data.")

    # 1. Data Loading
    @st.cache_data
    def load_data():
        file_path = "vulnerability_results.parquet"
        try:
            df = pd.read_parquet(file_path)
            # Ensure coordinates are numeric
            df['Latitude'] = pd.to_numeric(df['Latitude'], errors='coerce')
            df['Longitude'] = pd.to_numeric(df['Longitude'], errors='coerce')
            df = df.dropna(subset=['Latitude', 'Longitude'])
            return df
        except Exception as e:
            st.error(f"Error loading {file_path}. Make sure the file exists. Error: {e}")
            return pd.DataFrame()

    df = load_data()

    if not df.empty:
        # 2. Sidebar Filters
        st.sidebar.header("Map Filters")

        # Risk Label Filter
        if 'risk_label' in df.columns:
            all_risks = df['risk_label'].unique().tolist()
            # Default selection
            selected_risks = st.sidebar.multiselect(
                "Select Risk Levels",
                options=all_risks,
                default=all_risks
            )
            
            # Filter DataFrame
            filtered_df = df[df['risk_label'].isin(selected_risks)]
        else:
            st.warning("Column 'risk_label' not found in dataset.")
            filtered_df = df
            selected_risks = []

        # Show raw data option
        if st.sidebar.checkbox("Show Raw Data"):
            st.write(filtered_df.head(100))

        # 3. Mappings for Visualization
        # Color Mapping: Red (High), Yellow (Moderate), Green (Low)
        # Format: [R, G, B, A]
        def get_color(risk_label):
            if risk_label == 'High Risk':
                return [255, 0, 0, 180]    # Red
            elif risk_label == 'Moderate Risk':
                return [255, 255, 0, 180]  # Yellow
            elif risk_label == 'Low Risk':
                return [0, 255, 0, 180]    # Green
            else:
                return [200, 200, 200, 180] # Grey for unknown

        # Elevation Mapping
        def get_elevation(risk_label):
            if risk_label == 'High Risk':
                return 1500
            elif risk_label == 'Moderate Risk':
                return 500
            elif risk_label == 'Low Risk':
                return 100
            else:
                return 50

        # Apply mappings to new columns for PyDeck to read
        # Note: It's often more performant to map in Pandas than in JS callback for simple cases
        if 'risk_label' in filtered_df.columns:
            filtered_df['color'] = filtered_df['risk_label'].map(get_color)
            filtered_df['elevation'] = filtered_df['risk_label'].map(get_elevation)

        # 4. 3D Mapping with PyDeck
        # Center map on UK
        initial_view_state = pdk.ViewState(
            latitude=54.0,
            longitude=-2.0,
            zoom=6,
            pitch=45,
            bearing=0
        )

        # Define the 3D Column Layer
        column_layer = pdk.Layer(
            "ColumnLayer",
            data=filtered_df,
            get_position=["Longitude", "Latitude"],
            get_elevation="elevation",
            elevation_scale=1,
            radius=200,  # Adjust radius as needed based on data density
            get_fill_color="color",
            pickable=True,
            auto_highlight=True,
        )

        # Render the Deck
        r = pdk.Deck(
            layers=[column_layer],
            initial_view_state=initial_view_state,
            map_style="mapbox://styles/mapbox/dark-v9",
            tooltip={
                "html": "<b>Risk Level:</b> {risk_label}<br><b>Lat:</b> {Latitude}<br><b>Lon:</b> {Longitude}",
                "style": {"backgroundColor": "steelblue", "color": "white"}
            }
        )

        st.pydeck_chart(r)

        # Display stats
        st.markdown(f"### Displaying {len(filtered_df)} incidents")
        if 'risk_label' in filtered_df.columns:
            st.bar_chart(filtered_df['risk_label'].value_counts())
    else:
        st.info("No vulnerability data available.")

# --- PAGE 2: DISRUPTION SEVERITY PREDICTION ---
elif page == "Disruption Severity Predictor":
    st.title("🚌 Bus Route Disruption Severity Predictor")
    st.markdown("Predict disruption risk for routes between any two bus stops")
    
    # Load Model
    @st.cache_resource
    def load_disruption_model():
        try:
            with open("disruption_severity_model.pkl", "rb") as f:
                artifacts = dill.load(f)
            return artifacts
        except Exception as e:
            st.error(f"Could not load disruption model. Please run 'disruption_severity_prediction.ipynb' first. Error: {e}")
            return None

    artifacts = load_disruption_model()
    
    if artifacts:
        model = artifacts["model"]
        encoders = artifacts["encoders"]
        feature_names = artifacts["feature_names"]
        stop_names = artifacts["stop_names"]
        stop_coords = artifacts["stop_coordinates"]
        metadata = artifacts["metadata"]
        
        # Display model info
        st.sidebar.markdown("### 📊 Model Information")
        st.sidebar.metric("Model Accuracy", f"{metadata['accuracy']*100:.1f}%")
        st.sidebar.metric("Available Stops", len(stop_names))
        st.sidebar.metric("Training Samples", f"{metadata['training_samples']:,}")
        
        # User Inputs
        st.markdown("### Select Your Route")
        col1, col2 = st.columns(2)
        
        with col1:
            origin_stop = st.selectbox(
                "🟢 Origin Stop",
                options=sorted(stop_names),
                help="Select your starting bus stop"
            )
            
        with col2:
            destination_stop = st.selectbox(
                "🔴 Destination Stop",
                options=sorted([s for s in stop_names if s != origin_stop]),
                help="Select your destination bus stop"
            )
        
        # Advanced Options
        with st.expander("⚙️ Advanced Prediction Options"):
            col3, col4, col5 = st.columns(3)
            
            with col3:
                travel_time = st.slider("Expected Travel Time (min)", 5, 120, 30)
                hour_of_day = st.slider("Hour of Day", 0, 23, datetime.now().hour)
                
            with col4:
                day_of_week = st.select_slider(
                    "Day of Week",
                    options=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                    value="Wednesday"
                )
                day_map = {"Monday": 2, "Tuesday": 3, "Wednesday": 4, "Thursday": 5, 
                          "Friday": 6, "Saturday": 7, "Sunday": 1}
                day_encoded = day_map[day_of_week]
                
            with col5:
                month = st.selectbox("Month", list(range(1, 13)), index=datetime.now().month - 1)
                is_planned = st.checkbox("Planned Roadworks Expected?", value=False)
        
        # Prediction Button
        if st.button("🔮 Predict Disruption Severity", type="primary"):
            try:
                # Get coordinates
                origin_coords = stop_coords.get(origin_stop, {'Latitude': 0, 'Longitude': 0})
                dest_coords = stop_coords.get(destination_stop, {'Latitude': 0, 'Longitude': 0})
                
                # Calculate average position (simplified route representation)
                avg_lat = (origin_coords['Latitude'] + dest_coords['Latitude']) / 2
                avg_lon = (origin_coords['Longitude'] + dest_coords['Longitude']) / 2
                
                # Prepare input features for ORIGIN
                origin_encoded = encoders['StopPointName'].transform([origin_stop])[0]
                
                # Use most common reason and progress as defaults
                reason_default = encoders['Reason'].transform(['roadworks'])[0]
                progress_default = encoders['Progress'].transform(['open'])[0]
                
                input_data = pd.DataFrame([{
                    'Latitude': avg_lat,
                    'Longitude': avg_lon,
                    'start_hour': hour_of_day,
                    'start_day_of_week': day_encoded,
                    'start_month': month,
                    'duration_days': travel_time,
                    'is_weekend': 1 if day_of_week in ['Saturday', 'Sunday'] else 0,
                    'is_planned': 1 if is_planned else 0,
                    'description_length': 100,
                    'summary_length': 50,
                    'Reason_encoded': reason_default,
                    'Progress_encoded': progress_default,
                    'StopPointName_encoded': origin_encoded
                }])
                
                # Ensure correct feature order
                input_data = input_data[feature_names]
                
                # Predict
                prediction = model.predict(input_data)[0]
                probabilities = model.predict_proba(input_data)[0]
                
                # Get class order
                class_labels = metadata['classes']
                prob_dict = dict(zip(class_labels, probabilities))
                
                # Display Results
                st.markdown("---")
                st.markdown("## 📊 Prediction Results")
                
                # Severity Badge
                severity_colors = {
                    'Severe': '🔴',
                    'Moderate': '🟡',
                    'Normal': '🟢'
                }
                st.markdown(f"### {severity_colors.get(prediction, '⚪')} Predicted Severity: **{prediction}**")
                
                # Probability bars
                col_prob1, col_prob2, col_prob3 = st.columns(3)
                
                with col_prob1:
                    st.metric("🟢 Normal", f"{prob_dict.get('Normal', 0)*100:.1f}%")
                with col_prob2:
                    st.metric("🟡 Moderate", f"{prob_dict.get('Moderate', 0)*100:.1f}%")
                with col_prob3:
                    st.metric("🔴 Severe", f"{prob_dict.get('Severe', 0)*100:.1f}%")
                
                # Interpretation
                st.markdown("### 💡 Interpretation")
                if prediction == 'Severe':
                    st.error("""
                    **⚠️ High Disruption Risk Detected**
                    - Expect significant delays (20+ minutes likely)
                    - Consider alternative routes or transport modes
                    - Check for road closures or major incidents
                    """)
                elif prediction == 'Moderate':
                    st.warning("""
                    **⚠️ Moderate Disruption Risk**
                    - Some delays possible (5-15 minutes typical)
                    - Monitor real-time updates
                    - Plan for slight schedule adjustments
                    """)
                else:
                    st.success("""
                    **✅ Normal Service Expected**
                    - Minimal disruption anticipated
                    - Route should operate normally
                    - Standard travel times expected
                    """)
                
                # 3D Route Visualization
                st.markdown("---")
                st.markdown("## 🗺️ Route Visualization")
                
                # Prepare route data
                route_data = pd.DataFrame([
                    {
                        'name': origin_stop,
                        'lat': origin_coords['Latitude'],
                        'lon': origin_coords['Longitude'],
                        'type': 'origin'
                    },
                    {
                        'name': destination_stop,
                        'lat': dest_coords['Latitude'],
                        'lon': dest_coords['Longitude'],
                        'type': 'destination'
                    }
                ])
                
                # Line data for route path
                line_data = pd.DataFrame([{
                    'start': [origin_coords['Longitude'], origin_coords['Latitude']],
                    'end': [dest_coords['Longitude'], dest_coords['Latitude']],
                    'severity': prediction
                }])
                
                # Color mapping for severity
                severity_color_map = {
                    'Severe': [255, 0, 0, 200],      # Red
                    'Moderate': [255, 165, 0, 200],  # Orange
                    'Normal': [0, 255, 0, 200]       # Green
                }
                
                line_color = severity_color_map.get(prediction, [128, 128, 128, 200])
                
                # Center map on route
                center_lat = avg_lat
                center_lon = avg_lon
                
                # Calculate zoom based on distance
                lat_diff = abs(origin_coords['Latitude'] - dest_coords['Latitude'])
                lon_diff = abs(origin_coords['Longitude'] - dest_coords['Longitude'])
                max_diff = max(lat_diff, lon_diff)
                
                if max_diff < 0.01:
                    zoom = 13
                elif max_diff < 0.05:
                    zoom = 11
                elif max_diff < 0.1:
                    zoom = 10
                else:
                    zoom = 9
                
                initial_view_state = pdk.ViewState(
                    latitude=center_lat,
                    longitude=center_lon,
                    zoom=zoom,
                    pitch=45,
                    bearing=0
                )
                
                # Route line layer
                line_layer = pdk.Layer(
                    "LineLayer",
                    data=line_data,
                    get_source_position="start",
                    get_target_position="end",
                    get_color=line_color,
                    get_width=5,
                    pickable=True,
                )
                
                # Stop markers layer
                icon_data = {
                    "origin": {
                        "url": "https://img.icons8.com/emoji/48/green-circle-emoji.png",
                        "width": 128,
                        "height": 128,
                        "anchorY": 128
                    },
                    "destination": {
                        "url": "https://img.icons8.com/emoji/48/red-circle-emoji.png",
                        "width": 128,
                        "height": 128,
                        "anchorY": 128
                    }
                }
                
                # Scatterplot layer for stops
                scatter_layer = pdk.Layer(
                    "ScatterplotLayer",
                    data=route_data,
                    get_position=["lon", "lat"],
                    get_color="[255, 255, 255, 255]",
                    get_radius=150,
                    pickable=True,
                )
                
                # Text layer for stop names
                text_layer = pdk.Layer(
                    "TextLayer",
                    data=route_data,
                    get_position=["lon", "lat"],
                    get_text="name",
                    get_size=16,
                    get_color=[255, 255, 255, 255],
                    get_angle=0,
                    get_text_anchor="'middle'",
                    get_alignment_baseline="'bottom'",
                )
                
                # Render map
                r = pdk.Deck(
                    layers=[line_layer, scatter_layer, text_layer],
                    initial_view_state=initial_view_state,
                    map_style="mapbox://styles/mapbox/dark-v10",
                    tooltip={
                        "text": "{name}\nSeverity: " + prediction
                    }
                )
                
                st.pydeck_chart(r)
                
                # Route Details
                st.markdown("### 📍 Route Details")
                route_info_col1, route_info_col2 = st.columns(2)
                
                with route_info_col1:
                    st.info(f"""
                    **Origin**: {origin_stop}  
                    **Coordinates**: ({origin_coords['Latitude']:.4f}, {origin_coords['Longitude']:.4f})
                    """)
                
                with route_info_col2:
                    st.info(f"""
                    **Destination**: {destination_stop}  
                    **Coordinates**: ({dest_coords['Latitude']:.4f}, {dest_coords['Longitude']:.4f})
                    """)
                
            except Exception as e:
                st.error(f"Prediction Error: {e}")
                st.exception(e)
    else:
        st.warning("""
        ### ⚠️ Model Not Found
        
        Please run the **disruption_severity_prediction.ipynb** notebook first to train the model.
        
        Steps:
        1. Open `disruption_severity_prediction.ipynb`
        2. Run all cells
        3. Wait for `disruption_severity_model.pkl` to be generated
        4. Refresh this app
        """)
