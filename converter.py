import os
import glob
import re
import pandas as pd
import xml.etree.ElementTree as ET
from datetime import timedelta

# --- CONFIGURATION ---
# This matches the specific folder path you requested
ROOT_FOLDER = '/Users/biplovgautam/Desktop/college/4 semester/BigDataCourseWork/timetable_london/Falcon Buses_237/21332_106265_2026-01-02_16-02-13_current'
OUTPUT_FILE = 'Falcon_Buses_Master_Dataset.csv'

def parse_iso_duration(duration_str):
    """
    Converts ISO 8601 duration strings (e.g., 'PT1M30S') into total seconds.
    """
    if not duration_str:
        return 0
    
    # Extract hours, minutes, seconds using regex
    hours = re.search(r'(\d+)H', duration_str)
    minutes = re.search(r'(\d+)M', duration_str)
    seconds = re.search(r'(\d+)S', duration_str)
    
    total_seconds = 0
    if hours:
        total_seconds += int(hours.group(1)) * 3600
    if minutes:
        total_seconds += int(minutes.group(1)) * 60
    if seconds:
        total_seconds += int(seconds.group(1))
        
    return total_seconds

def get_namespace(element):
    """
    Extracts the namespace from an XML element to ensure robust finding.
    """
    m = re.match(r'\{.*\}', element.tag)
    return m.group(0) if m else ''

def extract_operating_profile(root, ns):
    """
    Extracts the complex rules about WHEN this specific file is valid.
    """
    # 1. Date Range
    start_date = "Unknown"
    end_date = "Open-Ended"
    
    period = root.find('.//txc:OperatingPeriod', ns)
    if period is not None:
        s = period.find('txc:StartDate', ns)
        e = period.find('txc:EndDate', ns)
        if s is not None: start_date = s.text
        if e is not None: end_date = e.text

    # 2. Operating Days (e.g., Monday, Saturday, Holidays)
    active_days = []
    
    # Regular Days
    regular = root.find('.//txc:RegularDayType/txc:DaysOfWeek', ns)
    if regular is not None:
        for day in regular:
            # Strip namespace to get just "Monday", "Saturday", etc.
            active_days.append(day.tag.split('}')[-1])
            
    # Bank Holidays (Critical for your Dec 29-31 files)
    bank_holidays = root.find('.//txc:BankHolidayOperation/txc:DaysOfOperation', ns)
    if bank_holidays is not None:
        for day in bank_holidays:
            active_days.append(day.tag.split('}')[-1])

    return start_date, end_date, "|".join(active_days)

def parse_transxchange_file(file_path):
    """
    Parses a single XML file and returns a list of flattened dictionaries (rows).
    """
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
        
        # dynamic namespace handling
        ns_url = get_namespace(root).strip('{}')
        ns = {'txc': ns_url}
        
        filename = os.path.basename(file_path)
        
        # --- 1. GET METADATA ---
        start_date, end_date, days = extract_operating_profile(root, ns)
        
        # Get Line Name (e.g., "12", "28", "436")
        line_name = "Unknown"
        line_elem = root.find('.//txc:Line/txc:LineName', ns)
        if line_elem is not None:
            line_name = line_elem.text

        # --- 2. BUILD LOOKUP TABLES ---
        
        # Stops Lookup: Ref -> {Name, Lat, Lon}
        stops_lookup = {}
        for stop in root.findall('.//txc:AnnotatedStopPointRef', ns):
            ref = stop.find('txc:StopPointRef', ns).text
            name = stop.find('txc:CommonName', ns).text
            loc = stop.find('txc:Location', ns)
            lat = loc.find('txc:Latitude', ns).text
            lon = loc.find('txc:Longitude', ns).text
            stops_lookup[ref] = {'Name': name, 'Lat': lat, 'Lon': lon}

        # Route Links: ID -> (FromRef, ToRef)
        link_lookup = {}
        for section in root.findall('.//txc:RouteSection', ns):
            for link in section.findall('txc:RouteLink', ns):
                lid = link.get('id')
                f = link.find('txc:From/txc:StopPointRef', ns).text
                t = link.find('txc:To/txc:StopPointRef', ns).text
                link_lookup[lid] = (f, t)

        # Pattern Sections: ID -> List of {LinkRef, Duration}
        pattern_lookup = {}
        for p_section in root.findall('.//txc:JourneyPatternSection', ns):
            sid = p_section.get('id')
            sequence = []
            for timing in p_section.findall('txc:JourneyPatternTimingLink', ns):
                lref = timing.find('txc:RouteLinkRef', ns).text
                run_time = parse_iso_duration(timing.find('txc:RunTime', ns).text)
                sequence.append({'LinkRef': lref, 'RunTime': run_time})
            pattern_lookup[sid] = sequence

        # Pattern ID -> Pattern Section Ref
        # We need this because VehicleJourneys point to Patterns, which point to Sections
        jp_to_section = {}
        for jp in root.findall('.//txc:JourneyPattern', ns):
            jp_id = jp.get('id')
            # Usually only one section ref per pattern in standard bus files
            sec_ref = jp.find('txc:JourneyPatternSectionRefs', ns)
            if sec_ref is not None:
                jp_to_section[jp_id] = sec_ref.text

        # --- 3. PROCESS JOURNEYS ---
        rows = []
        
        for vj in root.findall('.//txc:VehicleJourney', ns):
            vj_code = vj.find('txc:VehicleJourneyCode', ns).text
            dep_time = vj.find('txc:DepartureTime', ns).text
            jp_ref = vj.find('txc:JourneyPatternRef', ns).text
            
            # Resolve the data chain: VehicleJourney -> Pattern -> Section -> Links -> Stops
            if jp_ref in jp_to_section:
                section_id = jp_to_section[jp_ref]
                if section_id in pattern_lookup:
                    journey_links = pattern_lookup[section_id]
                    
                    current_offset = 0
                    seq_counter = 1
                    
                    for item in journey_links:
                        link_ref = item['LinkRef']
                        duration = item['RunTime']
                        
                        # Get Stop Details
                        if link_ref in link_lookup:
                            stop_a_id, stop_b_id = link_lookup[link_ref]
                            stop_a = stops_lookup.get(stop_a_id, {})
                            stop_b = stops_lookup.get(stop_b_id, {})
                            
                            # CREATE THE ROW
                            row = {
                                'Source_File': filename,
                                'Line': line_name,
                                'Journey_Code': vj_code,
                                'Departure_Time': dep_time,
                                'Operating_Profile': days,
                                'Valid_From': start_date,
                                'Valid_To': end_date,
                                'Stop_Sequence': seq_counter,
                                'From_Stop_Name': stop_a.get('Name'),
                                'From_Lat': stop_a.get('Lat'),
                                'From_Lon': stop_a.get('Lon'),
                                'To_Stop_Name': stop_b.get('Name'),
                                'To_Lat': stop_b.get('Lat'),
                                'To_Lon': stop_b.get('Lon'),
                                'Travel_Time_Sec': duration,
                                'Accumulated_Delay_Sec': current_offset
                            }
                            rows.append(row)
                            
                            # Increment for next hop
                            current_offset += duration
                            seq_counter += 1
                            
        return rows

    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
        return []

def main():
    all_data = []
    
    # 1. Verify Path
    if not os.path.exists(ROOT_FOLDER):
        print(f"ERROR: The folder path does not exist:\n{ROOT_FOLDER}")
        return

    print(f"Scanning directory: {ROOT_FOLDER}")
    
    # 2. Find files (Recursive search to handle subfolders just in case)
    search_path = os.path.join(ROOT_FOLDER, "**", "*.xml")
    files = glob.glob(search_path, recursive=True)
    
    if not files:
        # Fallback: Try searching non-recursively in case structure is flat
        search_path = os.path.join(ROOT_FOLDER, "*.xml")
        files = glob.glob(search_path)

    print(f"Found {len(files)} XML files.")
    
    if len(files) == 0:
        print("No XML files found. Please check permissions or file extensions.")
        return

    # 3. Process Files
    for i, file in enumerate(files):
        # Print progress every 10 files
        if i % 10 == 0:
            print(f"Processing {i+1}/{len(files)}: {os.path.basename(file)}")
            
        file_data = parse_transxchange_file(file)
        all_data.extend(file_data)
        
    # 4. Save Output
    print("Building Master DataFrame...")
    if all_data:
        df = pd.DataFrame(all_data)
        df.to_csv(OUTPUT_FILE, index=False)
        
        print("------------------------------------------------")
        print(f"SUCCESS! Transformation complete.")
        print(f"Master dataset saved to: {os.path.abspath(OUTPUT_FILE)}")
        print(f"Total Rows Generated: {len(df)}")
        print(f"Unique Lines Found: {df['Line'].unique()}")
        print("------------------------------------------------")
    else:
        print("Processing finished, but no data rows were generated. Please inspect XML content.")

if __name__ == "__main__":
    main()