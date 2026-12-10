"""Read-only application audit; all learners in memory, no training or real DB writes."""
from pathlib import Path
import sys, json, copy, time, math, hashlib
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
import numpy as np
from tutor_engine import TutorEngine, ACTIVE_FEATURES
from adaptive_policy import build_diagnostic_plan, TEXT, LISTEN, SPEAK, VISUAL
from temporal_features import TemporalHistory, temporal_features_before_answer, observe_temporal_exercise, prep_hgb_frame
from speech_scoring import SpeechScorer
from types import SimpleNamespace
import launch_tutor

r=Path(__file__).resolve().parents[2]
e=TutorEngine();report={}
s=e.new_learner('INDEPENDENT AUDIT',list(e._v2_topics))
report['diagnostic_topic_formats']={t:sorted({a['format'] for a in s['session']['plan'] if e.words[a['word_id']]['topic_id']==t}) for t in s['topics']}
report['launcher']={'actual_raw_features':len(ACTIVE_FEATURES)}
class Health:
 def __enter__(self):return self
 def __exit__(self,*a):pass
 def read(self,*a):return json.dumps({'status':'ready','raw_features':len(ACTIVE_FEATURES)}).encode()
with patch.object(launch_tutor,'urlopen',return_value=Health()):report['launcher']['accepts_healthy_v2']=launch_tutor.ready()
for i in range(12):
 q=s['session']['pending'];e.answer(s,q['id'],e.words[q['word_id']]['target_word']);e.next_step(s)
e.start_session(s)
probes={}
for i in range(6):
 if s['stage']=='intro':
  started=s['session']['pending']['started_at'];e.complete_intro(s);probes.setdefault('intro_timer_reset',s['session']['pending']['started_at']!=started)
 q=s['session']['pending'];wid=q['word_id'];fmt=q['format'];word=e.words[wid]
 if fmt==SPEAK:
  e.answer(s,q['id'],word['target_word']);a=s['attempts'][-1]
  probes['speak_typed_fallback']={k:a.get(k) for k in ['format','correct','speak_tries','speak_eventually_passed','pronunciation']}
 elif fmt==VISUAL:
  h0,p0=e.histories(s);before=(h0.target_count,len(p0.recent_text),p0.attempt_count)
  choice=next(o['option_key'] for o in q['visual_options'] if o['word_id']==wid)
  exposed=e.payload(s)['question']['visual_options'];mx=max(exposed,key=lambda o:o['cosine_similarity']);probes['visual_answer_leak']={'max_similarity':mx['cosine_similarity'],'max_similarity_is_target':mx['option_key']==choice}
  e.answer(s,q['id'],choice);h1,p1=e.histories(s)
  probes['visual_model_history']={'before_total_text_profile_total':before,'after_total_text_profile_total':(h1.target_count,len(p1.recent_text),p1.attempt_count),'word_text_history':h1.word_formats.get((wid,TEXT)),'last_temporal_mode':list(h1.wf_events)[-1] if h1.wf_events else None}
 else:e.answer(s,q['id'],word['target_word'])
 e.next_step(s)
report['flow_probes']=probes
# Hint answer is not an independently observed wrong answer, but currently logged as one.
t=e.new_learner('HINT AUDIT',['animals']);q=t['session']['pending'];e.request_hint(t,q['id']);e.answer(t,q['id'],e.words[q['word_id']]['target_word']);h,p=e.histories(t)
report['hint_record']={'correct':t['attempts'][-1]['correct'],'assisted_correct':t['attempts'][-1]['assisted_correct'],'history_targets':h.target_count,'history_correct':h.correct_count}
# Simulation mutates the same learner and reset cannot go below simulated prior_day.
before=e.effective_day(s);e.warp_time(s,delta_days=14);warped=e.effective_day(s);e.start_session(s)
if s['stage']=='intro':e.complete_intro(s)
q=s['session']['pending'];e.answer(s,q['id'],e.words[q['word_id']]['target_word']);e.next_step(s);e.warp_time(s,reset=True)
report['simulation']={'same_learner_id':s['id'],'before_day':before,'warped_day':warped,'after_reset_offset':s['demo_time_offset_days'],'after_reset_effective_day':e.effective_day(s),'last_record_simulated':s['attempts'][-1]['time_simulated']}
# Canonical dataset keys differ from file IDs.
missing=[]
for w in e.catalog['words']:
 if w['id'] not in e.difficulty_lookup.word_stats:
  missing.append({'id':w['id'],'word_key':w['word_key'],'canonical_count':e.difficulty_lookup.word_stats.get(w['word_key']),'runtime_count':e.difficulty_lookup.word_stats.get(w['id'])})
report['source_key_mismatches']=missing
# Actual frozen HGB: reproduce full causal forgetting curves without retraining.
words=list(e._v2_words);rows=[];metas=[];deltas=[0,10/1440,1/24,.25,1,3,7,14]
for prior in [1,0]:
 for mode in [TEXT,LISTEN]:
  for wid in words:
   key=e.words[wid]['word_key'];h=TemporalHistory()
   filler=[e.words[w]['word_key'] for w in words if w!=wid][:6]
   for i,fw in enumerate(filler):
    for fm,c in [(TEXT,0 if i in [1,4] else 1),(LISTEN,0 if i==2 else 1)]:observe_temporal_exercise({'days':0,'source_format':fm,'tokens':[{'word_key':fw,'correct':c}]},h)
   observe_temporal_exercise({'days':.05,'source_format':mode,'tokens':[{'word_key':key,'correct':prior}]},h)
   for dt in deltas:rows.append(temporal_features_before_answer(h,key,mode,.05+dt))
   metas.append((key,mode,prior))
import pandas as pd
df=pd.DataFrame(rows);wa,wfa,lc=e.difficulty_lookup.transform(df.target_word.tolist(),df['format'].tolist());df['oof_word_acc_smoothed']=wa;df['oof_wf_acc_smoothed']=wfa;df['log1p_oof_word_count']=lc
pr=e.hist_gbdt.predict_proba(prep_hgb_frame(df))[:,1].reshape(-1,8);viol=[]
for meta,pred in zip(metas,pr):
 for j,d in enumerate(np.diff(pred)):
  if d>1e-6:viol.append({'word':meta[0],'format':meta[1],'prior_correct':meta[2],'from_day':deltas[j],'to_day':deltas[j+1],'from_probability':float(pred[j]),'to_probability':float(pred[j+1]),'jump':float(d)})
report['hgb_actual_time_monotonicity']={'curves':len(metas),'upward_steps':len(viol),'worst':max(viol,key=lambda v:v['jump']) if viol else None}
# Test-double isolates the grading rule from ASR correctness; not human-speech accuracy evidence.
class FakeASR:
 def transcribe(self,*a,**kw):return [SimpleNamespace(text='gato')],None
sc=SpeechScorer();sc._model=FakeASR()
audio=(r/'web/static/audio_es/elefante.wav').read_bytes();ref=r/'web/static/audio_es/gato.wav'
graded=sc.score_audio(audio,'gato',ref)
report['speech_rule_with_forced_correct_transcript']={k:graded[k] for k in ['passed','pronunciation_score','transcript_score','acoustic_score','feedback']}
# End-to-end timing includes actual feature extraction, committee and auxiliary regressions.
lat=[]
for _ in range(5):
 t0=time.perf_counter();e.score(s,list(e._v2_words.values()),TEXT);lat.append((time.perf_counter()-t0)*1000)
report['runtime_score_batch100_ms']={'all':lat,'median':float(np.median(lat))}
out=r/'outputs/v2_independent_audit';out.mkdir(exist_ok=True)
(out/'probes.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
