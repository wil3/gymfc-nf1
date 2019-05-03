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
        self.labels = []

        self.unit_rotation = "deg/s"
        self.input_size = 14
        self.colors = []
        self.alpha = 0

    def load_data(self, filepath, input_size):
        data = np.loadtxt(filepath, delimiter=",", skiprows=1)
        states = data[:, 0:input_size]
        rewards = data[:, input_size]
        actions = data[:, input_size + 1 : input_size + 1 + 4]
        targets = data[:, input_size + 1 + 4:input_size + 1 + 4 + 3]

        rpys = states[:,0:3]
        error = rpys - targets

        return states, rewards, actions, targets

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
        num_subplots = 3

        f, ax = plt.subplots(num_subplots, sharex=True, sharey=False)
        f.set_size_inches(10, 5)
        plt.setp([a.get_xticklabels() for a in f.axes[:-1]], visible=False)

        for d in self.flight_log_dirs:
            filepath = os.path.join(d, self.flight_log_name)
            states, rewards, actions, desired_rpy = self.load_data(filepath, self.input_size)
            true_rpy = states[:,0:3] + desired_rpy
            accel_xyz = states[:,3:6]
            orient_quat = states[:,6:10]
            motor_rpy = states[:,10:14]

            self.plot_flight(ax, 
                  "",
                  0.5,
                  true_rpy,
                  desired_rpy,
                  accel_xyz,
                  orient_quat,
                  motor_rpy,
                  rewards,
                  actions
                 )

        plt.show()


    def plot_flight(self, ax, 
                  label,
                  alpha,
                  true_rpy,
                  desired_rpy,
                  accel_xyz,
                  orient_quat,
                  motor_rpy,
                  rewards,
                  actions
                  ):
        """
        Args:
            ax: An array of axis for the subplot that was created
        """

        actual_r = true_rpy[:,0]
        actual_p = true_rpy[:,1]
        actual_y = true_rpy[:,2]
        desired_r = desired_rpy[:,0]
        desired_p = desired_rpy[:,1]
        desired_y = desired_rpy[:,2]
        t = np.array(range(len(desired_r)))

        errorbars = False
        noise = False

        show_legend = True
        r_ref_label = "\Large$\Omega^*_\phi$"
        p_ref_label = "\Large$\Omega^*_\\theta$"
        y_ref_label = "\Large$\Omega^*_\psi$"


        res_linewidth = 2
        linestyles = ["c", "m", "b", "g"]
        reflinestyle = "k--"
        error_linestyle = "r--"
        marker = ","

        ax[0].set_ylabel("Roll ({})".format(self.unit_rotation))
        ax[1].set_ylabel("Pitch ({})".format(self.unit_rotation))
        ax[2].set_ylabel("Yaw ({})".format(self.unit_rotation))
        # Since we have a shcared X axis, set the last one
        ax[-1].set_xlabel("Time (s)")


        for i in range(3):
            ax[i].grid(True)
            ax[i].legend(loc="right")



        """ ROLL """

        # Highlight the starting x axis
        #ax[0].axhline(0, color="#AAAAAA")

        if errorbars:
            ax[0].plot(t, desired_r -  threshold , error_linestyle, alpha=0.5)
            ax[0].plot(t, desired_r +  threshold , error_linestyle, alpha=0.5)

        ax[0].plot(t, desired_r, reflinestyle, label=r_ref_label)
        ax[0].plot(t, actual_r,   label=label, linewidth=res_linewidth, marker=marker, alpha=alpha)



        """ PITCH """

        #ax[1].axhline(0, color="#AAAAAA")
        if errorbars:
            ax[1].plot(t, desired_p -  threshold , error_linestyle, alpha=0.5)
            ax[1].plot(t, desired_p +  threshold , error_linestyle, alpha=0.5)

        if noise:
            measured_p = measured_rates[i][:,1]
            ax[1].plot(t, measured_p ,  label=labels, linewidth=res_linewidth, alpha=0.2)
        ax[1].plot(t, desired_p, reflinestyle, label=r_ref_label)
        ax[1].plot(t, actual_p,   label=label, linewidth=res_linewidth, marker=marker, alpha=alpha)



        """ YAW """

        #ax[2].axhline(0, color="#AAAAAA")
        ax[2].plot(t, np.concatenate([ [0], desired_y[1:]]), reflinestyle, label=y_ref_label)
        if errorbars:
            ax[2].plot(t, desired_y -  threshold , error_linestyle, alpha=0.5)
            ax[2].plot(t, desired_y +  threshold , error_linestyle, alpha=0.5)
        ax[2].plot(t, desired_y, reflinestyle, label=r_ref_label)
        ax[2].plot(t, actual_y,   label=label, linewidth=res_linewidth, marker=marker, alpha=alpha)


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

        # Motor values 
        if len(motors) > 0:
            #ax[subplot_index].set_ylabel("PWM (\Large$\mu$s)")
            ax[subplot_index].set_ylabel("Motor Control Signal (\%)")


            for i in range(len(motors)):
                alpha = 1
                if len(self.alphas) > 0:
                    alpha = self.alphas[i]
                m0 = motors[i][:,0]/1000.0
                m1 = motors[i][:,1]/1000.0
                m2 = motors[i][:,2]/1000.0
                m3 = motors[i][:,3]/1000.0
                 
                ax[subplot_index].plot(t, m0, label="{} M1".format(self.labels[i]), linestyle=':', color=colors[i], alpha=alpha)#, color=motorcolor[i][0])
                ax[subplot_index].plot(t, m1, label="{} M2".format(self.labels[i]), linestyle="-", color=colors[i], alpha=alpha)#, color=motorcolor[i][1],)
                ax[subplot_index].plot(t, m2, label="{} M3".format(self.labels[i]), linestyle="-.", color=colors[i], alpha=alpha)#, color=motorcolor[i][2],)
                ax[subplot_index].plot(t, m3, label="{} M4".format(self.labels[i]), linestyle='--', color=colors[i], alpha=alpha)#color=motorcolor[i][3],
                ax[subplot_index].legend( loc='upper right', ncol=4)

            subplot_index += 1
        """

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('input', nargs="+", help='Single file or directory')
    parser.add_argument('--filename', help='Single file or directory')

    args = parser.parse_args()



    plotter = TaskPlotter(args.input, args.filename)
    plotter.plot_flights()
