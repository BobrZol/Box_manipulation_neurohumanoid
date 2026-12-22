// Члены HandControl. Обмен Modbus и сервисы выполняются в одной callback group.
rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr tactile_;
rclcpp::TimerBase::SharedPtr polling_;

/**
 * Вход: нет параметров.
 * Выход: void.
 * Описание функции: включает чтение двух ладоней с общей временной меткой.
 */
void start_palms() {
    tactile_ = create_publisher<sensor_msgs::msg::Image>("/box/palms", 1);
    polling_ = create_wall_timer(std::chrono::milliseconds(20),
                                 std::bind(&HandControl::read_palms, this));
}

/**
 * Вход: нет параметров.
 * Выход: void. Публикует только полную пару матриц.
 * Описание функции: читает 112 регистров с адреса 4900 каждой RH56DFTP.
 */
void read_palms() {
    if (!left_connected_ || !right_connected_) return;
    sensor_msgs::msg::Image msg;
    const auto start = now();
    std::array<uint16_t, 224> data{};
    if (modbus_read_registers(ctx_left_, 4900, 112, data.data()) != 112 ||
        modbus_read_registers(ctx_right_, 4900, 112, data.data() + 112) != 112 ||
        (now() - start).seconds() > 0.020) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Invalid palm pair");
        return;
    }
    msg.header.stamp = start;
    msg.header.frame_id = "left_then_right";
    msg.height = 16;
    msg.width = 14;
    msg.encoding = "16UC1";
    msg.is_bigendian = false;
    msg.step = 28;
    msg.data.resize(msg.step * msg.height);
    for (size_t index = 0; index < data.size(); ++index) {
        const size_t row = 8 * (index / 112) + 7 - index % 8;
        const size_t col = (index % 112) / 8;
        const size_t pos = row * msg.step + 2 * col;
        msg.data[pos] = data[index] & 255;
        msg.data[pos + 1] = data[index] >> 8;
    }
    tactile_->publish(msg);
}
