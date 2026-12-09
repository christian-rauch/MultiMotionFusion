#pragma once

#if defined(ROS1)
    #include <ros/ros.h>
    #include <std_srvs/Trigger.h>
    #include <std_srvs/SetBool.h>
    #include <cob_srvs/SetInt.h>
    #include <cob_srvs/SetString.h>
    using namespace std_srvs;
    using namespace cob_srvs;
#elif defined(ROS2)
    #include <rclcpp/rclcpp.hpp>
    #include <std_srvs/srv/trigger.hpp>
    #include <std_srvs/srv/set_bool.hpp>
    #include <std_msgs/msg/int32.hpp>
    #include <rcl_interfaces/msg/set_parameters_result.hpp>
    #include <unordered_map>
    #include <unordered_set>
    using namespace std_srvs::srv;
#endif

// manually include some headers here, since they are missing from 'GUI.h'
#include <list>
#include "Core/Utils/Resolution.h"
#include "Core/Model/Model.h"
#include "GUI.h"

#include "Core/MultiMotionFusion.h"

class RosInterface {
public:
    RosInterface(GUI **gui, MultiMotionFusion **modelling);

#if defined(ROS1)
    bool on_reset(std_srvs::Trigger::Request &req, std_srvs::Trigger::Response &res);

    bool on_inhibit(std_srvs::SetBool::Request &req, std_srvs::SetBool::Response &res);

    bool on_pause(std_srvs::SetBool::Request &req, std_srvs::SetBool::Response &res);

    bool on_deactivate(cob_srvs::SetInt::Request &req, cob_srvs::SetInt::Response &res);

    bool on_set_odom_init(cob_srvs::SetString::Request &req, cob_srvs::SetString::Response &res);

    bool on_set_icp_refine(std_srvs::SetBool::Request &req, std_srvs::SetBool::Response &res);

    bool on_set_segm_mode(cob_srvs::SetString::Request &req, cob_srvs::SetString::Response &res);
#elif defined(ROS2)
    bool on_reset(Trigger::Request::ConstSharedPtr req, Trigger::Response::SharedPtr res);

    bool on_inhibit(SetBool::Request::ConstSharedPtr req, SetBool::Response::SharedPtr res);

    bool on_pause(SetBool::Request::ConstSharedPtr req, SetBool::Response::SharedPtr res);

    template<bool P>
    bool on_start_stop(Trigger::Request::ConstSharedPtr req, Trigger::Response::SharedPtr res);

    void declare_parameters(OdometryConfig &odom_cfg, SegmentationConfiguration &segm_cfg);

    void on_deactivate(const std_msgs::msg::Int32::ConstSharedPtr msg);

    bool on_set_icp_refine(SetBool::Request::ConstSharedPtr req, SetBool::Response::SharedPtr res);

    rcl_interfaces::msg::SetParametersResult on_validate_parameters(const std::vector<rclcpp::Parameter> &parameters);

    void on_parameters_set(const std::vector<rclcpp::Parameter> &parameters);
#endif

#if defined(ROS2)
    rclcpp::Node::SharedPtr n;
#endif

private:
    // pointer to a pointer to the GUI, since the GUI will not have been
    // allocated yet when this class is constructed
    GUI **gui;

    MultiMotionFusion **modelling;

#if defined(ROS1)
    std::unique_ptr<ros::NodeHandle> n;
    ros::ServiceServer srv_reset;
    ros::ServiceServer srv_inhibit;
    ros::ServiceServer srv_pause;
    ros::ServiceServer srv_deactivate_model;
    ros::ServiceServer srv_set_odom_init;
    ros::ServiceServer srv_set_icp_refine;
    ros::ServiceServer srv_set_segm_mode;
#elif defined(ROS2)
    rclcpp::Service<Trigger>::SharedPtr srv_reset;
    rclcpp::Service<SetBool>::SharedPtr srv_inhibit;
    rclcpp::Service<SetBool>::SharedPtr srv_pause;
    rclcpp::Service<Trigger>::SharedPtr srv_start;
    rclcpp::Service<Trigger>::SharedPtr srv_stop;
    rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr sub_deactivate_model;
    rclcpp::Service<SetBool>::SharedPtr srv_set_icp_refine;
    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_validate_handle;
    rclcpp::node_interfaces::PostSetParametersCallbackHandle::SharedPtr param_set_handle;

    // valid values for the string parameters
    const std::unordered_map<std::string, std::unordered_set<std::string>> valid_parameter_values{
        {"odom_init", {{}, "kp", "tf"}},
        {"segm_mode", {{}, "flow_crf"}},
    };
#endif
};
