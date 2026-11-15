import pandas as pd
import re

def normalize_feature_name(f):
    f = f.lower().strip()
    f = f.replace('/', '_per_')
    f = re.sub(r'[^a-z0-9]+', '_', f)
    # handle common synonyms
    synonyms = {
        'total_length_of_fwd_packets': 'fwd_total_payload_bytes', # approx? or header?
        'flow_duration': 'flow_duration',
        'init_win_bytes_forward': 'fwd_init_win_bytes',
        'init_win_bytes_backward': 'bwd_init_win_bytes',
        'fwd_packet_length_max': 'fwd_payload_bytes_max',
        'fwd_packet_length_min': 'fwd_payload_bytes_min',
        'fwd_packet_length_mean': 'fwd_payload_bytes_mean',
        'fwd_packet_length_std': 'fwd_payload_bytes_std',
        'bwd_packet_length_max': 'bwd_payload_bytes_max',
        'bwd_packet_length_min': 'bwd_payload_bytes_min',
        'bwd_packet_length_mean': 'bwd_payload_bytes_mean',
        'bwd_packet_length_std': 'bwd_payload_bytes_std',
        'flow_bytes_per_s': 'bytes_rate',
        'flow_packets_per_s': 'packets_rate',
        'fwd_packets_per_s': 'fwd_packets_rate',
        'bwd_packets_per_s': 'bwd_packets_rate',
        'down_up_ratio': 'down_up_rate',
        'active_mean': 'active_mean',
        'active_std': 'active_std',
        'active_max': 'active_max',
        'active_min': 'active_min',
        'idle_mean': 'idle_mean',
        'idle_std': 'idle_std',
        'idle_max': 'idle_max',
        'idle_min': 'idle_min',
        'min_packet_length': 'min_payload_bytes',
        'max_packet_length': 'max_payload_bytes',
        'packet_length_mean': 'mean_payload_bytes',
        'packet_length_std': 'std_payload_bytes',
        'packet_length_variance': 'variance_payload_bytes',
        'fin_flag_count': 'fin_flag_counts',
        'syn_flag_count': 'syn_flag_counts',
        'rst_flag_count': 'rst_flag_counts',
        'psh_flag_count': 'psh_flag_counts',
        'ack_flag_count': 'ack_flag_counts',
        'urg_flag_count': 'urg_flag_counts',
        'ece_flag_count': 'ece_flag_counts',
        'cwe_flag_count': 'cwr_flag_counts', # cwe is typo in cicids?
        'average_packet_size': 'avg_segment_size',
        'avg_fwd_segment_size': 'fwd_avg_segment_size',
        'avg_bwd_segment_size': 'bwd_avg_segment_size',
        'fwd_header_length': 'fwd_total_header_bytes', # CICIDS has two Fwd Header Lengths?
        'bwd_header_length': 'bwd_total_header_bytes',
        'fwd_iat_total': 'fwd_packets_iat_total',
        'fwd_iat_mean': 'fwd_packets_iat_mean',
        'fwd_iat_std': 'fwd_packets_iat_std',
        'fwd_iat_max': 'fwd_packets_iat_max',
        'fwd_iat_min': 'fwd_packets_iat_min',
        'bwd_iat_total': 'bwd_packets_iat_total',
        'bwd_iat_mean': 'bwd_packets_iat_mean',
        'bwd_iat_std': 'bwd_packets_iat_std',
        'bwd_iat_max': 'bwd_packets_iat_max',
        'bwd_iat_min': 'bwd_packets_iat_min',
        'flow_iat_mean': 'packets_iat_mean',
        'flow_iat_std': 'packet_iat_std',
        'flow_iat_max': 'packet_iat_max',
        'flow_iat_min': 'packet_iat_min',
        'subflow_fwd_packets': 'subflow_fwd_packets',
        'subflow_bwd_packets': 'subflow_bwd_packets',
        'subflow_fwd_bytes': 'subflow_fwd_bytes',
        'subflow_bwd_bytes': 'subflow_bwd_bytes',
        'act_data_pkt_fwd': 'fwd_act_data_pkts',
        'min_seg_size_forward': 'fwd_min_seg_size',
        'total_fwd_packets': 'fwd_packets',
        'total_backward_packets': 'bwd_packets',
        'destination_port': 'dst_port'
    }
    return synonyms.get(f, f)

def generate_alignment():
    # Read BCCC
    bccc_features = []
    with open('../../reports/cross_dataset/existing_pipeline_audit.md') as f:
        for line in f:
            if line.startswith('- '):
                bccc_features.append(line.strip()[2:])
    
    # Read CICIDS
    cicids_df = pd.read_csv('../../reports/cross_dataset/cicids2017_schema.csv')
    cicids_cols = cicids_df.iloc[0]['columns'].split(', ')
    
    alignment = []
    common = []
    
    for c in cicids_cols:
        if c == 'Label':
            continue
        norm_c = normalize_feature_name(c)
        if norm_c in bccc_features:
            alignment.append({
                'BCCC_Feature': norm_c,
                'CICIDS_Feature': c,
                'Compatibility': 'semantically compatible',
                'Reason': 'Mapped known flow features',
                'Selected': 'Yes'
            })
            common.append((norm_c, c))
        else:
            # Maybe some exact matches?
            if c.lower() in bccc_features:
                alignment.append({
                    'BCCC_Feature': c.lower(),
                    'CICIDS_Feature': c,
                    'Compatibility': 'exact compatible',
                    'Reason': 'Exact lowercase match',
                    'Selected': 'Yes'
                })
                common.append((c.lower(), c))
            else:
                alignment.append({
                    'BCCC_Feature': '',
                    'CICIDS_Feature': c,
                    'Compatibility': 'incompatible',
                    'Reason': f'No direct mapping found for {c} -> {norm_c}',
                    'Selected': 'No'
                })
                
    mapped_bccc = [x['BCCC_Feature'] for x in alignment if x['BCCC_Feature'] != '']
    for b in bccc_features:
        if b not in mapped_bccc and b not in ['label']:
            alignment.append({
                'BCCC_Feature': b,
                'CICIDS_Feature': '',
                'Compatibility': 'BCCC-only',
                'Reason': 'Not present in CICIDS2017',
                'Selected': 'No'
            })

    # Save mapping
    pd.DataFrame(alignment).to_csv('../../reports/cross_dataset/feature_alignment.csv', index=False)
    
    with open('../../reports/cross_dataset/common_features.txt', 'w') as f:
        for b, c in common:
            f.write(f"{b},{c}\n")

    summary = pd.DataFrame({
        'BCCC': [b for b, c in common],
        'CICIDS': [c for b, c in common]
    })
    summary.to_csv('../../reports/cross_dataset/common_feature_summary.csv', index=False)
    
    print(f"Alignment generated. {len(common)} common features identified.")

if __name__ == '__main__':
    generate_alignment()
