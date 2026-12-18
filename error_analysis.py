"""Summarize the frozen retrospective predictions without retuning."""
import pandas as pd
from pathlib import Path
out = Path('results')
df = pd.read_csv(out/'test_scores.csv')
df['error_type'] = (df.actual==df.flag).map({True:'T',False:'F'}) + df.flag.map({0:'N',1:'P'})
by_period = pd.crosstab(df.time,df.error_type).reindex(columns=['TN','FP','FN','TP'],fill_value=0)
by_period['recall'] = by_period.TP / (by_period.TP + by_period.FN)
by_period['precision'] = by_period.TP / (by_period.TP + by_period.FP)
by_period.to_csv(out/'errors_by_period.csv')
errors = df[df.flag != df.actual].copy()
errors['wrong_class_score'] = errors.score.where(errors.flag==1,1-errors.score)
errors.sort_values('wrong_class_score',ascending=False).to_csv(out/'errors.csv',index=False)
print(by_period.round(3))
print(errors.groupby('error_type').score.describe().round(3))
