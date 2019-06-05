import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH
from hpbandster.core.worker import Worker
import logging
import os
import os.path
import numpy as np

from scipy.optimize import curve_fit
from gymfc.envs.fc_env import FlightControlEnv 
from jinja2 import FileSystemLoader, Environment

#import matplotlib.pyplot as plt

class Sim(FlightControlEnv):

    def __init__(self, aircraft_config, config_filepath=None, max_sim_time=1, verbose=False):
        super().__init__(aircraft_config, config_filepath=config_filepath, verbose=verbose)
        self.max_sim_time = max_sim_time

class PIDWorker(Worker):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)



        d = "/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/data/oscilliscope/processed"
        self.step_files = [os.path.join(d, "rpm_25.csv"), os.path.join(d, "rpm_50.csv"), os.path.join(d, "rpm_75.csv"), os.path.join(d, "rpm_100.csv")]
        self.cmds = [0.25, 0.5, 0.75, 1]
        self.template_dir = "/data/wil/projects/gymfc/training/software/gymfc-nf1/digitaltwin/models/motor"
        template_filename = "model.sdf.template.xml"
        loader = FileSystemLoader(self.template_dir)
        env = Environment(loader=loader)
        self.template = env.get_template(template_filename)

        self.dataset = []
        for f in self.step_files:
          self.dataset.append(np.loadtxt(f, delimiter=",", skiprows=1)) 

    def compute(self, config, budget, working_directory, *args, **kwargs):

        # Write the SDF file with the PID config so it can be read in by Gazebo
        sdf = self.template.render(config)
        nounce = np.random.randint(0, 10000)
        sdf_file = os.path.join(self.template_dir, "model-{}.sdf".format(nounce))
        with open(sdf_file, "w") as f:
            f.write(sdf)

        validate_score = self.validate(sdf_file)
        print ("Score=", validate_score)
        return  ({
            "loss" : validate_score, # This is what is trying to be minimized
            "info" : {}
        
        })
    def validate(self, sdf):

        results = []
        for cmd in self.cmds:
            env = Sim(sdf)
            ob = env.reset()
            ts = []
            rpms = []
            while True:
                ob = env.step_sim(np.array([cmd]))
                ts.append(env.sim_time)
                rpms.append(env.esc_motor_angular_velocity[0])
                # Only do rising
                if env.sim_time > 1.0:
                    #cmd = np.zeros(1)
                    break
                #if env.sim_time > 2.0:
                #    break
            results.append((ts, rpms))
            env.close()

        return self.score(results)

    def mse(self, t, actual, desired):
        err = actual - desired
        percent_error = np.minimum(np.abs(err) / np.max(desired), np.ones(len(actual))) 
        return np.sum(np.power(percent_error, 2))/len(actual)

    def itae(self, t, actual, desired):
        err = actual - desired
        percent_error = np.minimum(np.abs(err) / np.max(desired), np.ones(len(actual))) 
        return np.sum(t * np.abs(percent_error))

    def iae(self, t, actual, desired):
        err = actual - desired
        percent_error = np.minimum(np.abs(err) / np.max(desired), np.ones(len(actual))) 
        return np.sum(np.abs(percent_error))

    def ise(self, t, actual, desired):
        err = actual - desired
        percent_error = np.minimum(np.abs(err) / np.max(desired), np.ones(len(actual))) 
        return np.sum(np.power(percent_error, 2))

    def itse(self, t, actual, desired):
        err = actual - desired
        percent_error = np.minimum(np.abs(err) / np.max(desired), np.ones(len(actual))) 
        return np.sum(t * np.power(percent_error, 2))


    def score(self, results):
        score = 0
        for i in range(len(self.dataset)):

            (sim_ts, sim_rpms) = results[i]

            measured_ts = self.dataset[i][:,0]
            measured_rpms = self.dataset[i][:,1]

            x = measured_ts[:len(measured_ts)//2]
            # XXX divide by 2 then multiple by 2 to undo
            # fn cant handle large values
            y = measured_rpms[:len(measured_ts)//2] /2.0

            xx = np.linspace(x.min(),x.max(), 10000)

            # or fit to a global function
            def func(x, A, B, x0, sigma):
                return A + B*np.tanh((x-x0)/sigma)

            fit, _ = curve_fit(func, x, y)
            fitted_rpms = func(sim_ts, *fit) * 2.0

            #plt.plot(sim_ts, sim_rpms, 'k')
            #plt.plot(sim_ts, fitted_rpms, color='r', linestyle='--')
            #plt.plot(x, y*2, color='b', marker="o")

            score += self.mse(sim_ts, sim_rpms, fitted_rpms)
            score += self.itae(sim_ts, sim_rpms, fitted_rpms)
            score += self.iae(sim_ts, sim_rpms, fitted_rpms)
            score += self.ise(sim_ts, sim_rpms, fitted_rpms)
            score += self.itse(sim_ts, sim_rpms, fitted_rpms)
        #plt.show()
        return score



    @staticmethod
    def get_configspace():
        cs = CS.ConfigurationSpace()
        pid_p = CSH.UniformFloatHyperparameter('pid_p', lower=1e-7, upper=10, default_value=1)
        pid_i = CSH.UniformFloatHyperparameter('pid_i', lower=0, upper=10, default_value=0)
        pid_d = CSH.UniformFloatHyperparameter('pid_d', lower=0, upper=10, default_value=0)

        #pid_imin = CSH.UniformFloatHyperparameter('pid_imin', lower=-1000, upper=0, default_value=0)
        pid_imax = CSH.UniformFloatHyperparameter('pid_imax', lower=0, upper=1000, default_value=0)

        tau = CSH.UniformFloatHyperparameter('tau', lower=0, upper=0.3, default_value=0.02)


        #pid_cmdmin = CSH.UniformIntegerHyperparameter('pid_cmdmin', lower=-500, upper=0, default_value=-200)
        pid_cmdmax = CSH.UniformFloatHyperparameter('pid_cmdmax', lower=0, upper=240, default_value=1)

        cs.add_hyperparameters([pid_p, pid_i, pid_d, pid_imax, pid_cmdmax, tau])
        #cs.add_hyperparameters([pid_p, pid_cmdmin, pid_cmdmax, tau])

        return cs

if __name__ == "__main__":
	worker = PIDWorker(run_id='0')
	cs = worker.get_configspace()
	config = cs.sample_configuration().get_dictionary()
	print(config)
	res = worker.compute(config=config, budget=400, working_directory='.')
	print(res)


