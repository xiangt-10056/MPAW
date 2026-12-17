#include "OusterRing.hpp"
#include <cassert>

int main()
{
    using Field = pcl::PCLPointField;
    pcl::PCLPointCloud2 points;
    points.width = 2;
    points.height = 2;
    points.is_bigendian = false;
    points.point_step = 4;
    points.row_step = 10;
    points.fields.resize(1);
    auto &field = points.fields.front();
    field.name = "ring";
    field.datatype = Field::UINT16;
    field.offset = 1;
    field.count = 1;
    points.data = {9,0,0,0, 9,1,0,0, 255,255, 9,63,0,0, 9,127,0,0, 255,255};
    const auto bytes = points.data;
    mpaw::normalizeOusterRing(points, 128);
    assert(points.data == bytes && field.datatype == Field::UINT8);
    mpaw::normalizeOusterRing(points, 128);
    auto check_invalid = [&](){
        bool caught = false;
        try { mpaw::normalizeOusterRing(points, 128); }
        catch (const std::invalid_argument &) { caught = true; }
        assert(caught);
    };
    points.data[15] = 128;
    check_invalid();
    points.data[15] = 0;
    points.data[16] = 1;
    field.datatype = Field::UINT16;
    check_invalid();
    points.data[16] = 0;
    points.is_bigendian = true;
    check_invalid();
    points.is_bigendian = false;
    points.data.pop_back();
    check_invalid();
    points.fields.clear();
    check_invalid();
}
