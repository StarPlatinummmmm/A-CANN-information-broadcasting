import brainpy as bp
import brainpy.math as bm
class ThetaPhaseErrorDecoder(bp.DynamicalSystemNS):
    learning_rule = "external_normalized_delta"
    def __init__(self,num_features,num_sen,prior_count,enabled=False):
        super().__init__()
        if enabled: raise ValueError("Use the external normalized delta readout")
        self.enabled=False
        self.num_sen=num_sen
        self.W_sen_back=bm.Variable(bm.zeros((0,0), dtype=bm.float32))
        self.w_back_activity_mass=bm.Variable(bm.zeros(0, dtype=bm.float32))
        self.w_back_feature_energy=bm.Variable(bm.zeros(0, dtype=bm.float32))
        self.w_back_prior_count=prior_count
    def read(self,query): return bm.zeros(self.num_sen,dtype=bm.float32)
