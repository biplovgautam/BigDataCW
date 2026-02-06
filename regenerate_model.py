"""
Quick script to regenerate the model file with dill serialization
This fixes the 'module main has no attribute predict_delay' error
"""

import dill
import os

# Check if old pickle file exists
if os.path.exists('disruption_severity_model.pkl'):
    print("Found existing model file...")
    
    # Try to load with pickle first
    try:
        import pickle
        with open('disruption_severity_model.pkl', 'rb') as f:
            artifacts = pickle.load(f)
        
        # Define predict_delay function properly
        def predict_delay(severity, duration_days, reason, is_planned):
            """
            Estimate delay in minutes based on disruption characteristics
            
            Parameters:
            - severity: 'Severe', 'Moderate', or 'Normal'
            - duration_days: Number of days disruption lasts
            - reason: Type of disruption
            - is_planned: Whether disruption is planned (0 or 1)
            
            Returns:
            - delay_minutes: Estimated delay in minutes
            """
            base_delay = {
                'Severe': 30,
                'Moderate': 10,
                'Normal': 2
            }
            
            # Start with base delay for severity
            delay = base_delay.get(severity, 10)
            
            # Adjust for duration (longer disruptions = more delays)
            if duration_days > 90:
                delay *= 1.5
            elif duration_days > 30:
                delay *= 1.3
            elif duration_days < 7:
                delay *= 0.8
            
            # Adjust for reason
            high_impact_reasons = ['roadclosed', 'accident', 'emergencyengineeringwork']
            if reason in high_impact_reasons:
                delay *= 1.4
            
            # Planned disruptions might have better diversion routes
            if is_planned == 1:
                delay *= 0.9
            
            # Add some variability (realistic range)
            import random
            random.seed(42)  # For reproducibility
            delay = delay * random.uniform(0.8, 1.2)
            
            return round(delay, 1)
        
        # Replace the delay_predictor function
        artifacts['delay_predictor'] = predict_delay
        
        # Re-save with dill
        with open('disruption_severity_model.pkl', 'wb') as f:
            dill.dump(artifacts, f)
        
        print("✓ Successfully regenerated model with dill serialization")
        print(f"   File size: {os.path.getsize('disruption_severity_model.pkl') / 1024 / 1024:.2f} MB")
        print(f"   Stop points available: {len(artifacts['stop_names'])}")
        print(f"   Accuracy: {artifacts['metadata']['accuracy']*100:.1f}%")
        
        # Test loading with dill
        with open('disruption_severity_model.pkl', 'rb') as f:
            test_artifacts = dill.load(f)
        
        # Test the delay predictor function
        test_delay = test_artifacts['delay_predictor']('Severe', 120, 'roadclosed', 1)
        print(f"\n✓ Delay predictor test: {test_delay} minutes")
        print("\n✅ Model is ready to use in Streamlit!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n⚠️  Please run the full notebook 'disruption_severity_prediction.ipynb' to generate the model.")

else:
    print("❌ Model file not found!")
    print("Please run 'disruption_severity_prediction.ipynb' first to train and save the model.")
