import argparse
import numpy as np
import matplotlib   
import matplotlib.pyplot as plt
import os

class TaskPlotter:
    def __init__(self, flight_log_dirs, flight_log_name, labels=[]):
        """
        Args: 
            flight_log_dirs: A list of all directories storing flight logs
            flight_log_name: Name that exists in each flight_log_dirs to compare
            labels: List, in order of flight_log_dirs, of the name of the flight to compare
        """
        self.flight_log_dirs = flight_log_dirs
        self.flight_log_name = flight_log_name
        if len(labels) == 0:
            self.labels = ["Flight-{}".format(i) for i in range(len(flight_log_dirs))]
        else:
            self.labels = labels

        self.unit_rotation = "deg/s"
        self.alpha = 0
        self.colors = ["blue", "green", "magenta"]

        self.T = 0.001 # simulation time step

    def load_data(self, filepath):
        data = np.loadtxt(filepath, delimiter=",", skiprows=1)
        reward_size = 1
        action_size = 4
        actual_size = 3
        target_size = 3
        input_size = data.shape[1] - (reward_size + action_size + actual_size + target_size)

        start_index = 0
        states = data[:, start_index : start_index + input_size]
        start_index += input_size
        rewards = data[:, start_index]
        start_index += 1
        actions = data[:, start_index : start_index + 4]
        start_index += 4
        actual_rates = data[:, start_index : start_index + 3]
        start_index += 3
        target_rates = data[:, start_index : start_index + 3 ]

        return states, rewards, actions, actual_rates, target_rates

        """
        # All of the setpoints will be of the one that took the longest
        # This is needed if we are comparing episodes that are trying to finish
        # the quickest
        longest_t = t[0] # Start off with the first instance
        ep_index_most_samples = 0
        c = 0
        for ep_times in t:
            if len(ep_times) > len(longest_t):
                longest_t = ep_times
                ep_index_most_samples = c
            c+=1

        end_index = len(longest_t) - 1
        if end > 0:
            end_index = int(end/step_size) - 1
        print ("End=", end, " index=", end_index)

        longest_t = longest_t[:end_index]
        desired_rates = all_desired[ep_index_most_samples][:end_index]
        #threshold = threshold_percent * desired_rates
        desired_r = desired_rates[:,0]
        desired_p = desired_rates[:,1]
        desired_y = desired_rates[:,2]



        if len(motors) > 0:
            motors = motors[:,:end_index,:]
        if len(accel) > 0:
            accel = accel[:,:end_index,:]
        if len(rpms) > 0:
            rpms = rpms[:,:end_index,:]
        """



    def plot_flights(self):
        num_subplots = 4

        f, ax = plt.subplots(num_subplots, sharex=True, sharey=False)
        f.set_size_inches(10, 5)
        plt.setp([a.get_xticklabels() for a in f.axes[:-1]], visible=False)


        flight_data = []
        i=0
        for d in self.flight_log_dirs:
            filepath = os.path.join(d, self.flight_log_name)
            flight_data.append(self.load_data(filepath))

        # Asser targets are the same
        desired_rpy = [] 
        for _, _, _, _, flight_desired_rpy in flight_data:
            if len(desired_rpy) > 0:
                if not (desired_rpy == flight_desired_rpy).all():
                    raise SystemExit("Flights do not have same desired rates.")
            else:
                desired_rpy  = flight_desired_rpy


        t = np.array(range(len(desired_rpy[:,0])))

        r_ref_label = "$\Omega^*_\phi$"
        p_ref_label = "$\Omega^*_\\theta$"
        y_ref_label = "$\Omega^*_\psi$"
        reflinestyle = "k--"
        error_linestyle = "r--"
        desired_r = desired_rpy[:,0]
        desired_p = desired_rpy[:,1]
        desired_y = desired_rpy[:,2]
        errorbars = False

        if errorbars:
            ax[0].plot(t, desired_r -  threshold , error_linestyle, alpha=0.5)
            ax[0].plot(t, desired_r +  threshold , error_linestyle, alpha=0.5)
        ax[0].plot(t, desired_r, reflinestyle, label=r_ref_label)

        if errorbars:
            ax[1].plot(t, desired_p -  threshold , error_linestyle, alpha=0.5)
            ax[1].plot(t, desired_p +  threshold , error_linestyle, alpha=0.5)
        ax[1].plot(t, desired_p, reflinestyle, label=p_ref_label)

        if errorbars:
            ax[2].plot(t, desired_y -  threshold , error_linestyle, alpha=0.5)
            ax[2].plot(t, desired_y +  threshold , error_linestyle, alpha=0.5)
        ax[2].plot(t, desired_y, reflinestyle, label=y_ref_label)
        
        for data in flight_data:
            (states, rewards, actions, actual_rpy, desired_rpy) = data 

            accel_xyz = []
            orient_quat = []
            motor_rpy = []
            """
            accel_xyz = states[:,3:6]
            orient_quat = states[:,6:10]
            motor_rpy = states[:,10:14]
            """
            actions = (np.clip(actions, -1, 1) + 1) * 0.5

            self.plot_flight(ax, 
                  t,
                  self.labels[i],
                  self.colors[i],
                  0.5,
                  actual_rpy,
                  accel_xyz,
                  orient_quat,
                  motor_rpy,
                  rewards,
                  actions
                 )
            print (self.labels[i])
            self.performance_metrics(actual_rpy, desired_rpy, actions)

            i+=1

            #self.slice_flight(actual_rpy, desired_rpy)
        for i in range(3):
            ax[i].axhline(y=0, color='k')
            ax[i].grid(True)
            ax[i].legend(loc="right")

        ax[0].set_ylabel("Roll ({})".format(self.unit_rotation))
        ax[1].set_ylabel("Pitch ({})".format(self.unit_rotation))
        ax[2].set_ylabel("Yaw ({})".format(self.unit_rotation))
        # Since we have a shcared X axis, set the last one
        ax[-1].set_xlabel("Time (s)")

        plt.show()


    def performance_metrics(self, actual_rpy, desired_rpy, actions):
        error = np.sum(np.abs(actual_rpy - desired_rpy), axis=0)
        print ("\tTotal Error=", error)

        action_total = np.sum(actions, axis=0)
        print ("\tTotal output=", action_total)

        command_times = self.slice_flight(actual_rpy, desired_rpy)

        rate_oscillations = 0
        output_oscillations = 0
        for i in range(2):#range(len(command_times)):
            if i < len(command_times) -1:
                start = command_times[i]
                end = command_times[i+1] + 1
                rate_oscillations += self.rate_oscillation(actual_rpy[start:end,:])
                output_oscillations += self.output_oscillation(actions)

        print ("\tRate Oscillation Total=", rate_oscillations)
        print ("\tOutput Oscillation Total=", output_oscillations)

    def slice_flight(self, actual_rpy, desired_rpy):
        """
        Slice the flight into steps

        """

        current_command = None
        command_times = []
        for step in range(len(desired_rpy)):
            if (len(command_times) == 0) or (not (current_command == desired_rpy[step]).all()):
                command_times.append(step)
                current_command = desired_rpy[step]
        return command_times 
        # Now that we have each step we can analyze each slice
        #

    def output_oscillation(self, s):
        signal = s# * 1000.0
        m1 = signal[:,0]
        m2 = signal[:,1]
        m3 = signal[:,2]
        m4 = signal[:,3]

        N = len(m1) 
        T = self.T
        penalty = 0
        for m in [m1, m2, m3, m4]:
            f = np.linspace(0, 1 / T, N)[:N // 2]
            fft = np.fft.fft(m)
            amp = np.abs(fft)[:N // 2] * 1 / N
            penalty += np.sum(f * amp)
        return penalty


    def rate_oscillation(self, s):
        signal = s 
        r = signal[:,0]
        p = signal[:,1]
        y = signal[:,2]

        N = len(r) 
        T = self.T
        penalty = 0
        for ax in [r,p,y]:
            f = np.linspace(0, 1 / T, N)[:N // 2]
            fft = np.fft.fft(ax)
            amp = np.abs(fft)[:N // 2] * 1 / N
            penalty += np.sum(f * amp)
        return penalty

    def analyze(self, actual_rpy, desired_rpy):
        N = len(actual_rpy) 
        f = np.linspace(0, 1 / self.T, N)[:N // 2]

        fft = np.fft.fft(actual_rpy[:,0])
        amp = np.abs(fft)[:N // 2] * 1 / N

        """
        plt.figure()
        plt.ylabel("deg/s")
        plt.xlabel('t')
        plt.plot(range(len(actual_rpy[:,0])), actual_rpy[:,0])

        plt.figure()
        plt.ylabel("Amplitude")
        plt.xlabel("Frequency [Hz]")
        #print ("F=", f[:N //2], " A=", len(amp))
        plt.bar(f, amp , width=1.5)  # 1 / N is a normalization factor
        plt.show()
        """


        #print ("start=", start, " end=", end, " Amp=", amp)
        #for i in range(len(amp)):
        #    print ("f=", f[i], " amp=", amp[i])
        oscillation_penalty = np.sum(f * amp)
        print ("Penalty = ", oscillation_penalty)

    def plot_flight(self, ax, 
                  t,
                  label,
                    color,
                  alpha,
                  true_rpy,
                  accel_xyz,
                  orient_quat,
                  motor_rpy,
                  rewards,
                  u 
                  ):
        """
        Args:
            ax: An array of axis for the subplot that was created
            u: The control signal
        """

        actual_r = true_rpy[:,0]
        actual_p = true_rpy[:,1]
        actual_y = true_rpy[:,2]

        res_linewidth = 2

        ax[0].plot(t, actual_r, label=label, linewidth=res_linewidth, alpha=alpha, color=color)
        ax[1].plot(t, actual_p, label=label, linewidth=res_linewidth, alpha=alpha, color=color)
        ax[2].plot(t, actual_y, label=label, linewidth=res_linewidth, alpha=alpha, color=color)
        subplot_index = 3


        ## ACCEL 

        """

        if len(accel) > 0:
            ax[subplot_index].set_ylabel("Accel")

            for i in range(len(accel)):
                alpha = 1
                if len(self.alphas) > 0:
                    alpha = self.alphas[i]
                x = accel[i][:,0]
                y = accel[i][:,1]
                z = accel[i][:,2]
                ax[subplot_index].plot(t, x, label="x", linestyle=':', alpha=alpha)
                ax[subplot_index].plot(t, y, label="y", linestyle='-', alpha=alpha)
                ax[subplot_index].plot(t, z, label="z", linestyle='--', alpha=alpha)


            ax[subplot_index].legend(loc="right")
            subplot_index += 1


        motorcolor = [['b','r','#ff8000','#00ff00'], ['m']*4]

        if len(rpms) > 0:
            ax[subplot_index].set_ylabel("RPM")


            for i in range(len(rpms)):
                alpha = 1
                if len(self.alphas) > 0:
                    alpha = self.alphas[i]
                m0 = rpms[i][:,0]
                m1 = rpms[i][:,1]
                m2 = rpms[i][:,2]
                m3 = rpms[i][:,3]
                 
                ax[subplot_index].plot(t, m0, label="{} M1".format(self.labels[i]), linestyle=':', color=colors[i], alpha=alpha)#, color=motorcolor[i][0])
                ax[subplot_index].plot(t, m1, label="{} M2".format(self.labels[i]), linestyle="-", color=colors[i], alpha=alpha)#, color=motorcolor[i][1],)
                ax[subplot_index].plot(t, m2, label="{} M3".format(self.labels[i]), linestyle="-.", color=colors[i], alpha=alpha)#, color=motorcolor[i][2],)
                ax[subplot_index].plot(t, m3, label="{} M4".format(self.labels[i]), linestyle='--', color=colors[i], alpha=alpha)#color=motorcolor[i][3],
                ax[subplot_index].legend( loc='upper right', ncol=4)

            subplot_index += 1

        """
        # Motor values 
        if len(u) > 0:
            #ax[subplot_index].set_ylabel("PWM (\Large$\mu$s)")
            ax[subplot_index].set_ylabel("Motor Control Signal (\%)")

            i=0
            #if len(self.alphas) > 0:
            #    alpha = self.alphas[i]
            m0 = u[:,0]
            m1 = u[:,1]
            m2 = u[:,2]
            m3 = u[:,3]

            ax[subplot_index].plot(t, m0, label="{} M1".format(self.labels[i]), linestyle=':', color=color, alpha=alpha)#, color=motorcolor[i][0])
            ax[subplot_index].plot(t, m1, label="{} M2".format(self.labels[i]), linestyle="-", color=color, alpha=alpha)#, color=motorcolor[i][1],)
            ax[subplot_index].plot(t, m2, label="{} M3".format(self.labels[i]), linestyle="-.", color=color, alpha=alpha)#, color=motorcolor[i][2],)
            ax[subplot_index].plot(t, m3, label="{} M4".format(self.labels[i]), linestyle='--', color=color, alpha=alpha)#color=motorcolor[i][3],
            ax[subplot_index].legend( loc='upper right', ncol=4)

            subplot_index += 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('input', nargs="+", help='Single file or directory')
    parser.add_argument('--filename', help='Single file or directory')
  
    parser.add_argument('--labels', help="")

    args = parser.parse_args()
    
    labels = args.labels.split(",") if args.labels else [] 

    plotter = TaskPlotter(args.input, args.filename, labels=labels)
    plotter.plot_flights()
