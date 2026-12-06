from pathlib import Path
import pandas as pd
import yaml
from src.pipeline import run_master_pipeline


def test_pipeline_local_source(tmp_path):
    raw = tmp_path / 'raw.csv'
    pd.DataFrame({'uniq_id': [f'P{i}' for i in range(12)], 'price': [f'£{10+i*8}' for i in range(12)], 'customer_reviews': [f'on {i+1:02d} December 2025 // 4.0 out of 5 stars // {"Great" if i < 6 else "Poor"}' for i in range(12)]}).to_csv(raw,index=False)
    config = yaml.safe_load((Path(__file__).resolve().parents[1]/'config.yaml').read_text())
    config['data'].update(raw_path=str(raw), output_csv=str(tmp_path/'out.csv'), output_summary=str(tmp_path/'summary.csv'), output_run_report=str(tmp_path/'report.md'), output_img_dir=str(tmp_path/'images'))
    path=tmp_path/'config.yaml'; path.write_text(yaml.safe_dump(config))
    run_master_pipeline(str(path))
    df=pd.read_csv(tmp_path/'out.csv')
    assert len(df)==12 and df.Listing_ID.is_unique
    assert df.Source_Record_Count.eq(1).all()
    assert (tmp_path/'report.md').exists()
    assert len(list((tmp_path/'images').glob('*.png')))==3
