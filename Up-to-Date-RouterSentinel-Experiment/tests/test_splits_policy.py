import numpy as np
import pytest
import torch
from robustify.calibrate import fit_temperature, select_thresholds
from robustify.policy import apply_policy, policy_release_margin
from robustify.splits import partition_ids


def test_split_repair_reserves_entire_test_pool():
    train=[f'train{i}' for i in range(30)]
    test=[f'test{i}' for i in range(1100)]
    val=[f'val{i}' for i in range(20)]+test
    counts=dict(train=10,acquisition=5,selection=5,score_calibration=5,policy_calibration=5)
    parts,audit=partition_ids(train,val,test,test[:1000],counts,42)
    assert audit['disjoint_validation_pool']==20
    assert audit['removed_validation_overlap']==1100
    for key in ('selection','score_calibration','policy_calibration'):
        assert not set(parts[key]) & set(test)
    assert parts['test']==test[:1000]
    assert partition_ids(list(reversed(train)),list(reversed(val)),test,test[:1000],counts,42)==(parts,audit)
    with pytest.raises(ValueError,match='training and fixed test overlap'):
        partition_ids(train+test[:1],val,test,test[:1000],counts,42)


def test_actions_change_predictions_and_defer_without_release():
    # Native low risk, cautious rescue, review, and reject respectively.
    risk=torch.tensor([[.1,.7],[.8,.1],[.8,.9],[.8,.9]])
    detector=torch.tensor([.1,.8,.1,.99])
    out={'risk_logits':torch.logit(risk),'detector_logits':torch.logit(detector),
         'native_logits':torch.full((4,3),-2.),'cautious_logits':torch.full((4,3),2.)}
    calibration={'temperatures':dict(detector=1.,native=1.,cautious=1.),
                 'risk_threshold':.2,'detector_threshold':.5,'reject_threshold':.9}
    policy=apply_policy(out,calibration)
    assert policy['action'].tolist()==[0,1,2,3]
    assert policy['automated'].tolist()==[True,True,False,False]
    assert policy['logits'][1].gt(0).all()
    assert policy['logits'][0].lt(0).all()
    assert torch.isnan(policy['released_probabilities'][2:]).all()
    assert torch.equal(policy_release_margin(out,calibration).ge(0),policy['automated'])


def test_thresholds_meet_empirical_clean_coverage_and_handle_degeneracy():
    config={'calibration':dict(detector_clean_acceptance=.95,clean_coverage_target=.9,reject_detector_probability=.9)}
    scores=np.linspace(.01,.99,100)
    thresholds=select_thresholds(scores,scores,scores,config)
    assert (scores<=thresholds['risk_threshold']).mean()>=.9
    temp,fit=fit_temperature(np.ones(5),np.ones(5))
    assert temp==1 and fit['status']=='single_class_unfitted'
    temp,fit=fit_temperature(np.array([-2.,-1.,1.,2.]),np.array([0,0,1,1]))
    assert temp>0 and fit['status']=='fitted'
