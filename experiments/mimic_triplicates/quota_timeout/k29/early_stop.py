"""Receipt contract for exactly one previously interrupted, unreserved validation."""
from layout import JOB, read, optional, digest, need, shaobj
KEY='k29-1p6.r2'
REASON='user_approved_early_stop_after_round_9_quota_lookup_failure_round_10'
PIN={
 'selection':'b2c455dfa4af999d3e4602dd391fbca272e5f1f93056652fd0d6a45f64b788c8',
 'failure':'e92cdee946368bdcee904cf9197ad34749697b4b7486d4bae909d7e50f2ccc5a',
 'manifest':'a5cc552a1670b92e6a8925b216273b614eb802e1cd61aee64f18bbee7f4cb2f7',
 'process':'bf8377ee3a6299c88ee4bc3a098c229a85e6fa89943f92646b34c9d5e755b678',
 'start':'4b24c9f455a2dc58040f1ab090adf63a2a4daa76304b8ed479f6c26bbc643efb',
 'config':'1ddf1af17ec4208a9b0fb083875f99486cfa6a8e3bdc4515d35248f695213035',
 'round':'897969c4113d6fd9a298792f3768ff7535ea4c9b56e73671bc333890555e82e6',
 'code':'cf2b0f56907eb8e0b8f77d3f9aec5b07bf9327f02e138f1d4f5e07cbd0236905',
 'model':'5c0d12c40372fbf014a7340ce080110da01a3a1379b51ff968013ece250028bd',
 'train_detection':'4707027bac19ac47a823a0684e2aa6aefbc725d4cba593198d6696b019538a11',
 'detection':'cba3227324625bd135caaeac02b689e70b6de3dc503aaf317bcf3f8233076f3f',
 'release':'9458c8a1cea1cc565398125ebf26b059268a003464403384cbe269011f91f2f6',
 'ops':'d7c310a82125ac91333fc3cb25aed0761f8de1768f0a6c9d0dad5959822ac901',
 'pins':'b816b6799f9a1dcf20ef5cc934c195f184af5c56b8525db9c4fbe7cba171c35e'}
SCORE=.886134

def checked(d):
    return (d['status']=='SUCCESS_REPRODUCIBLE' and d['selected_code_round']==d['rounds']==9 and
        d['stop_reason']==REASON and d['best_score']==d['reproducible_score']==SCORE and
        d['code_sha256']==PIN['code'] and d['model_sha256']==PIN['model'] and
        d['revoked_versions']==73 and d['rejected_replays']==0 and d['standalone_identical'] is True
        and d['standalone_check']=='PASS' and d['diagnosis']=='COMPLETE')

def recovered(r,deep=False):
    """Never replace the failed Val process exit with zero. The independent freeze must also exit cleanly."""
    if r.key!=KEY:return False
    try:
        note=read(r.meta/'val.recovery.json')
        end=read(r.meta/'val.recovery.process.json')
        if not (note['run']==end['run']==KEY and end['phase']=='postval' and end['exit']==0
                 and end['proof']==digest(r.meta/'val.recovery.json') and note['reason']==REASON and
                 note['source']==PIN and note['status']=='VERIFIED' and
                 note['checks']=={'train':40,'validation':40,'review_files':2,'final':True,'no_test':True,'reconstructed':12}
                 and digest(r.meta/'val.process.json')==PIN['process']
                 and digest(r.meta/'val.interrupted.json')==PIN['failure']
                 and digest(r.meta/'val.start.json')==PIN['start']
                 and not (r.meta/'val.exit.json').exists()):
            return False
        if deep:
            w=read(r.host/'run_report.json')
            return (checked(w) and digest(r.host/'run_report.json')==note['sha256'] and digest(r.exp/'config.json')==PIN['config']
                    and digest(r.host/'selection.json')==PIN['selection'] and digest(r.host/'run_manifest.json')==PIN['manifest']
                    and digest(r.host/'rounds/round_0009/round.json')==PIN['round']
                    and w['script_optimization']['status']=='ORIGINAL' and w['script_optimization']['reason']=='no_safe_sites'
                    and w['script_optimization']['selected_sha256']==PIN['code'] and w['script_optimization']['model_turns']==0
                    and digest(r.host/'final_replay/feedback_cell_metrics.json')==note['frozen_metrics']
                    and digest(r.host/'rounds/round_0009/feedback_cell_metrics.json')==note['feedback_metrics']
                    and digest(JOB/'app.sha256')==PIN['release'] and digest(JOB/'ops_slots.sha256')==PIN['ops']
                    and note['frozen']==w['frozen_manifest_sha256'])
        return True
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):
        return False
